from pathlib import Path

# Defaults reproduce the released TALE model. Paths: datasets live next to the repo
# (<repo>/../datasets/{pretrain,finetune}); change DATASETS_ROOT to move them.
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_ROOT = PROJECT_ROOT.parent / 'datasets'

config = {
    "network": {
        "ecg_model": "vit_small",
        "num_leads": 12,
        # this part does not control builder/trainer
        "text_model": "ncbi/MedCPT-Query-Encoder",
        "free_layers": 12,  # freeze all 12 transformer layers of the text encoder (see main.py)
        # with free_layers=12: True also freezes the token-embedding table; False (TALE) keeps it trainable
        "freeze_text_embeddings": False,
        "feature_dim": 768,
        "projection_head": {
            "mlp_hidden_size": 256,
            "projection_size": 256,
        },
        # --- Ablation switches ---
        # Set False for the "w/o JEPA init" variant
        "use_jepa_init": True,
        # Stage-1 checkpoint (relative to pretrain/): the released JEPA encoder, or <out>/best_chkpt.pt
        # of your own ECG-JEPA/launch.sh run (an MAE checkpoint for the MAE-init variant)
        "stage1_ckpt": "../checkpoints/jepa_vit_small_stage1.pt",
        # True for "single-projection UMA": both UMA dropout views share one linear projection
        "uma_shared_proj": False,
    },
    "dataset": {
        "dataset_name": "mimic",
        "data_path": DATASETS_ROOT / "pretrain",
        # offline-shuffled copy written by pretrain/shuffle_train_offline.py ('train' = original)
        "train_name": "train_shuf",
        # label columns left out of the label vectors used by the Jaccard loss (e.g. ['abnormal'])
        "jaccard_exclude_labels": [],
    },
    "trainer": {
        # One GPU (80 GB), batch 1024. Total loss = L_CMA + L_UMA + local_loss_weight * L_local,
        # with L_local computed within groups of local_group_size records and averaged.
        "batch_size": 1024,
        "val_batch_size": 512,
        "max_epochs": 50,
        "num_workers": 6,
        "local_loss_weight": 2.0,
        "local_group_size": 256,     # L_local computed within groups of 256, then averaged
        "local_loss_checkpoint": True,
        # read contiguous blocks of 128 records of train_shuf (block order reshuffled each
        # epoch): the 85 GB train.npy does not fit in the page cache, so per-record random
        # reads are I/O bound. None = per-record DistributedSampler shuffle.
        "block_size": 128,
        "local_temp1": 4.0,
        "local_temp2": 5.0,
        "local_temp3": 10.0,
        "local_max_token_len": 256,
        "jaccard_t": 0.3,            # tau_J: J >= tau_J positive, 0 < J < tau_J soft negative
        "soft_neg_scale": 0.3,       # rho: denominator weight of soft negatives
        # multi-positive form of the Jaccard loss: 'in' = log of summed positives (paper Eq.),
        # 'out' = mean log-prob over positives (SupCon L_out); 'jaccard' weights positives by J
        "jaccard_pos_agg": "in",
        "jaccard_pos_weighting": "uniform",
        "use_uma_loss": True,        # L_UMA from MERL; set False for the "w/o L_UMA" variant
        # --- Ablation switches (our proposed components) ---
        "use_jaccard_mask": True,    # Set False for plain InfoNCE (no multi-positive / soft negatives)
        "use_local_loss": True,      # Set False for the "w/o L_local" variant
        "use_cma_loss": True,        # Set False for "w/o CMA" (L_CMA logged, not optimized)
        "local_text_granularity": "word",  # 'sentence' for the sentence-level L_local variant
        # --- Checkpoint selection / early stopping ---
        # 'mimic_recall': MIMIC val report-retrieval recall (no downstream data)
        # 'zeroshot_auc': avg zero-shot AUROC on the six downstream val sets (used in the paper)
        # Both best checkpoints (bestMimicVal / bestZeroShotAll) and `last` are always saved.
        "selection_metric": "zeroshot_auc",
        "patience": 5,
        "per_group_lr": False,       # False: the scheduler sets every param group to lr, so lr_text has no effect
        "max_steps_per_epoch": None,  # smoke tests only (e.g. Optuna driver --smoke)
        "seed": 42,                  # training seed (init, dropout, data order); must be >= 42
        "stop_after_epoch": None,    # int: stop after this epoch (the LR schedule still spans max_epochs)
    },
    "optimizer": {
        "params": {
            "lr": 3e-4,
            "lr_text": 3e-5,
            "weight_decay": 1e-3,
        },
    },
    "zeroshot": {
        "prompt_type": "CKEPE",
        "prompt_dict": PROJECT_ROOT / "zeroshot/CKEPE_prompt.json",
        "meta_data_path": DATASETS_ROOT / "finetune",
        "meta_split_path": PROJECT_ROOT / "finetune/data_split",
        "batch_size": 256,
        "num_workers": 8,

        "val_sets": {
            "ptbxl_super_class": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/super_class/ptbxl_super_class_val.csv",
            },
            "ptbxl_sub_class": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/sub_class/ptbxl_sub_class_val.csv",
            },
            "ptbxl_form": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/form/ptbxl_form_val.csv",
            },
            "ptbxl_rhythm": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/rhythm/ptbxl_rhythm_val.csv",
            },
            "icbeb": {
                "data_path": "icbeb",
                "split_path": "icbeb/icbeb_val.csv",
            },
            "chapman": {
                "data_path": "",
                "split_path": "chapman/chapman_val.csv",
            },
        },
    },
    "swanlab_name": "vit_small",
}


def apply_overrides(cfg, spec=None):
    """Override config entries for sweeps / ablations without editing this file.

    spec (default: env TALE_OVERRIDES) = "section.key=value,section.key=value",
    e.g. TALE_OVERRIDES="trainer.jaccard_t=0.2,trainer.soft_neg_scale=0.3".
    Values are parsed as Python literals (numbers, True/False, None); keys must exist.
    """
    import ast
    import os
    spec = os.environ.get('TALE_OVERRIDES', '') if spec is None else spec
    for item in filter(None, (s.strip() for s in spec.split(','))):
        path, value = item.split('=', 1)
        *parents, key = path.strip().split('.')
        d = cfg
        for p in parents:
            d = d[p]
        if key not in d:
            raise KeyError(f'unknown config key: {path}')
        try:
            d[key] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            d[key] = value.strip()
    return cfg
