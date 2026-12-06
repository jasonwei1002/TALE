# Baselines

MERL, SuPreME and MELP are re-evaluated with the same linear-probe and zero-shot protocol as
TALE. Their code and weights are not redistributed here; place them as below.

| Baseline | Code (`baselines/<name>/code`) | Weights |
|---|---|---|
| `merl/` | [cheliu-computation/MERL-ICML2024](https://github.com/cheliu-computation/MERL-ICML2024) | Google Drive folder linked in its README: `res18_best_encoder.pth` (linear probe), `res18_best_ckpt.pth` (zero-shot) → `baselines/merl/weights/` |
| `supreme/` | [mingscai/SuPreME](https://github.com/mingscai/SuPreME) | HF [`mingscai/SuPreME`](https://huggingface.co/mingscai/SuPreME) model `best_model.pth` → `baselines/supreme/weights/`; HF dataset `mingscai/SuPreME` (zero-shot prompts `zeroshot/eval_prompt.json`) → `baselines/supreme/hf_dataset/` |
| `melp/` | [HKU-MedAI/MELP](https://github.com/HKU-MedAI/MELP) with [fuying-wang/fairseq-signals](https://github.com/fuying-wang/fairseq-signals) | HF [`xjc1022/MELP-repro`](https://huggingface.co/xjc1022/MELP-repro) (full model) → `baselines/melp/weights_repro/` |

Commands (after `finetune/cache_downstream.py`):

```bash
# linear probing
cd finetune
python extract_features.py --method merl    --ckpt ../baselines/merl/weights/res18_best_encoder.pth --tag merl
python extract_features.py --method supreme --ckpt ../baselines/supreme/weights/best_model.pth --tag supreme
<melp-env>/bin/python extract_features_melp.py --ckpt ../baselines/melp/weights_repro --tag melp_repro
python linear_probe.py --tag merl            # likewise for the other tags

# zero-shot
cd ../zeroshot
python zeroshot_bootstrap.py predict --merl --ckpt ../baselines/merl/weights/res18_best_ckpt.pth --tag merl
python zeroshot_supreme.py --tag supreme_repro
<melp-env>/bin/python zeroshot_melp.py --model ../baselines/melp/weights_repro --tag melp_repro
```

- All three use MERL-style preprocessing (per-record min-max to [0, 1], aVL/aVF swapped), applied
  in `finetune/cache_downstream.py:merl_style`.
- MELP's `fairseq_signals_backbone` does not run on Python 3.12: use a separate environment
  with Python 3.10 (we used torch 2.5.1 and transformers 4.48.2) and install `fairseq-signals`
  in it.
- SuPreME's `vit1d.py` is vendored unchanged as `finetune/models/supreme_vit1d.py`.
