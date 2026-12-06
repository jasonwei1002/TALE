"""Optuna hyper-parameter search for Stage 2 (run from pretrain/; long-running, use tmux/screen).

Each trial launches `torchrun --nproc_per_node=1 main.py` as a subprocess with the sampled
values passed through TALE_OVERRIDES (see config.apply_overrides). The trainer appends one
row per epoch to <trial_dir>/selection_log.csv; this driver reads it, reports the running best
objective to Optuna and kills the run (whole process group, incl. DataLoader workers) when the
pruner says so. The trainer is not modified.

Objective: average zero-shot AUROC on the six downstream *validation* splits (column
`zeroshot_auc`; same rule as MERL/MELP/SuPreME; test splits are never used). MIMIC val
recall is stored per trial as a user attribute.

  python optuna_hpo.py --n-trials 20 --epochs 50 --const jaccard_t=0.1,soft_neg_scale=0.3
  python optuna_hpo.py --summary            # table of all trials (FAIL hidden)
  python optuna_hpo.py --smoke              # 2 trials x 2 epochs x 20 steps, separate study
The study lives in <repo>/checkpoints/optuna/<study>.db (SQLite) and resumes after a crash:
trials whose heartbeat stopped are marked FAIL and re-queued once.
"""
import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import optuna
from optuna.storages import RDBStorage, RetryFailedTrialCallback

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO / 'checkpoints' / 'optuna'

# reference configuration, evaluated first
BASELINE = {'lr': 3e-4, 'weight_decay': 1e-3, 'local_loss_weight': 2.0,
            'jaccard_t': 0.1, 'soft_neg_scale': 0.3, 'local_temp3': 10.0}


SPACE = {
    'lr': lambda t: t.suggest_float('lr', 1e-4, 1e-3, log=True),
    'weight_decay': lambda t: t.suggest_float('weight_decay', 1e-4, 1e-1, log=True),
    'local_loss_weight': lambda t: t.suggest_float('local_loss_weight', 0.5, 4.0),
    'jaccard_t': lambda t: t.suggest_categorical('jaccard_t', [0.1, 0.2, 0.3, 0.5]),
    'soft_neg_scale': lambda t: t.suggest_float('soft_neg_scale', 0.1, 1.0),
    'local_temp3': lambda t: t.suggest_float('local_temp3', 5.0, 20.0),
}


def sample(trial, const=None):
    """Searched parameters; names in `const` are held fixed (not suggested) at the given value."""
    const = const or {}
    p = {k: (const[k] if k in const else f(trial)) for k, f in SPACE.items()}
    for k, v in const.items():
        trial.set_user_attr(f'const_{k}', v)
    return p


def overrides(p, a):
    o = {
        'optimizer.params.lr': p['lr'],
        'optimizer.params.weight_decay': p['weight_decay'],
        'trainer.local_loss_weight': p['local_loss_weight'],
        'trainer.jaccard_t': p['jaccard_t'],
        'trainer.soft_neg_scale': p['soft_neg_scale'],
        'trainer.local_temp3': p['local_temp3'],
        'trainer.max_epochs': a.epochs,
        'trainer.selection_metric': 'zeroshot_auc',   # trainer-side early stopping on the same objective
        'trainer.patience': a.patience,
    }
    if a.max_steps:
        o['trainer.max_steps_per_epoch'] = a.max_steps
    spec = ','.join(f'{k}={v!r}' for k, v in o.items())
    return f'{spec},{a.fixed}' if a.fixed else spec


def read_log(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r.get('zeroshot_auc')]


def kill(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def should_prune(study, step, value, a):
    """Median rule with a noise margin: prune only if the running best is more than `prune_margin`
    below the median running best of the COMPLETE trials at the same epoch, from epoch `prune_warmup` on.
    A complete trial that early-stopped before `step` contributes its last running best (it is monotone)."""
    if step < a.prune_warmup:
        return False
    done = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    ref = [max(v for s, v in t.intermediate_values.items() if s <= step) for t in done
           if any(s <= step for s in t.intermediate_values)]
    if len(ref) < a.prune_startup:
        return False
    ref.sort()
    m = len(ref) // 2
    median = ref[m] if len(ref) % 2 else (ref[m - 1] + ref[m]) / 2
    return value < median - a.prune_margin


def make_objective(a):
    def objective(trial):
        p = sample(trial, a.const)
        tdir = ROOT / a.study / f'trial_{trial.number:03d}'
        if tdir.exists():          # retried trial: start clean
            shutil.rmtree(tdir)
        tdir.mkdir(parents=True)
        env = dict(os.environ, OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1',
                   SWANLAB_MODE=os.environ.get('SWANLAB_MODE', 'online'),
                   TALE_RUN=f'{a.study}_t{trial.number:03d}', TALE_OVERRIDES=overrides(p, a),
                   SWEEP_CKPT_FOLDER=str(tdir))
        print(f'[{time.strftime("%F %T")}] trial {trial.number} start {p}', flush=True)
        with open(tdir / 'train.log', 'w') as logf:
            proc = subprocess.Popen(['torchrun', '--nproc_per_node=1', 'main.py'], cwd=HERE, env=env,
                                    stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        reported, best, best_recall = 0, float('-inf'), float('-inf')
        try:
            while True:
                rows = read_log(tdir / 'selection_log.csv')
                for r in rows[reported:]:
                    ep = int(r['epoch'])
                    best = max(best, float(r['zeroshot_auc']))
                    best_recall = max(best_recall, float(r['mimic_recall']))
                    trial.report(best, ep)
                    trial.set_user_attr('epochs_done', ep + 1)
                    trial.set_user_attr('best_mimic_recall', best_recall)
                    print(f'  trial {trial.number} epoch {ep}: zs_val={float(r["zeroshot_auc"]):.3f} '
                          f'(best {best:.3f})  mimic_recall={float(r["mimic_recall"]):.4f}', flush=True)
                    if should_prune(trial.study, ep, best, a):
                        kill(proc)
                        trial.set_user_attr('status', 'pruned')
                        print(f'  trial {trial.number} pruned at epoch {ep}', flush=True)
                        for f in tdir.glob('*.pth'):   # keep logs, drop weights of pruned trials
                            f.unlink()
                        raise optuna.TrialPruned()
                reported = len(rows)
                if proc.poll() is not None:
                    break
                time.sleep(30)
        except BaseException:
            kill(proc)
            raise
        if proc.returncode != 0 or reported == 0:
            raise RuntimeError(f'trial {trial.number}: training exited with {proc.returncode}, '
                               f'{reported} epochs logged; see {tdir / "train.log"}')
        trial.set_user_attr('status', 'complete')
        print(f'[{time.strftime("%F %T")}] trial {trial.number} done: best zs_val={best:.3f}', flush=True)
        return best
    return objective


def summary(study):
    rows = []
    # FAIL trials (interrupted or crashed, re-queued as a later trial) are hidden; Optuna cannot delete them
    failed = [t.number for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    for t in study.trials:
        if t.state == optuna.trial.TrialState.FAIL:
            continue
        rows.append(dict(n=t.number, state=t.state.name, value=t.value,
                         epochs=t.user_attrs.get('epochs_done'), mimic=t.user_attrs.get('best_mimic_recall'),
                         **t.params))
    import pandas as pd
    df = pd.DataFrame(rows)
    with pd.option_context('display.width', 220, 'display.float_format', '{:.4g}'.format):
        print(df.to_string(index=False))
    if failed:
        print(f'hidden FAIL trials: {failed}')
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if done:
        print('best:', study.best_trial.number, study.best_value, study.best_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', default='stage2_hpo_v3')
    ap.add_argument('--n-trials', type=int, default=20,
                    help='complete + pruned trials wanted in the study (FAIL trials do not count)')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--prune-warmup', type=int, default=5,
                    help='first epoch index that may be pruned (epochs 0-4 are the LR warm-up, 10%% of 50)')
    ap.add_argument('--prune-margin', type=float, default=0.3,
                    help='prune only if this far (AUROC points) below the median; epoch-to-epoch noise of the '
                         'zero-shot val average is ~0.3-0.6')
    ap.add_argument('--prune-startup', type=int, default=4, help='complete trials needed before pruning')
    ap.add_argument('--max-steps', type=int, default=None, help='smoke tests only')
    ap.add_argument('--fixed', default='', help='extra TALE_OVERRIDES applied to every trial (not searched)')
    ap.add_argument('--const', default='', help='searched parameters to hold fixed, e.g. "soft_neg_scale=0.3"')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='2 trials x 2 epochs x 20 steps in study "smoke"')
    a = ap.parse_args()
    a.const = {k: float(v) for k, v in (kv.split('=') for kv in filter(None, a.const.split(',')))}
    assert set(a.const) <= set(SPACE), f'unknown --const keys: {set(a.const) - set(SPACE)}'
    if a.smoke:
        a.study, a.n_trials, a.epochs, a.max_steps = 'smoke', 2, 2, 20
    ROOT.mkdir(parents=True, exist_ok=True)
    storage = RDBStorage(f'sqlite:///{ROOT / (a.study + ".db")}', heartbeat_interval=60, grace_period=300,
                         heartbeat_stale_trial_callback=RetryFailedTrialCallback(max_retry=1))
    study = optuna.create_study(
        study_name=a.study, storage=storage, direction='maximize', load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=6),
        pruner=optuna.pruners.NopPruner())   # pruning is done by should_prune() above
    if a.summary:
        summary(study)
        return
    # re-seed on resume: a fixed seed would replay the same random start-up samples after a restart
    study.sampler = optuna.samplers.TPESampler(seed=len(study.trials), multivariate=True, n_startup_trials=6)
    if len(study.trials) == 0:
        study.enqueue_trial(BASELINE)
    # count only usable trials: FAIL ones (interrupts, crashes) are re-queued and
    # must not use up the budget, so --n-trials always means "complete + pruned trials wanted"
    usable = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    remaining = a.n_trials - len([t for t in study.trials if t.state in usable])
    if remaining > 0:
        study.optimize(make_objective(a), n_trials=remaining, catch=(RuntimeError,))
    summary(study)


if __name__ == '__main__':
    sys.exit(main())
