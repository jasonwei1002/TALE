from pathlib import Path

# Zero-shot test configuration (zeroshot_bootstrap.py). Downstream datasets live in
# <repo>/../datasets/finetune (see the README).
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_ROOT = PROJECT_ROOT.parent / 'datasets'

config = {
    "network": {
        "ecg_model": "vit_small",
        "num_leads": 12,
        # this part does not control builder/trainer
        "text_model": "ncbi/MedCPT-Query-Encoder",
        "free_layers": 12,
        "feature_dim": 768,
        "projection_head": {
            "mlp_hidden_size": 256,
            "projection_size": 256,
        },
        "use_jepa_init": False,  # all weights come from the evaluated checkpoint
    },
    "zeroshot": {
        "prompt_type": "CKEPE",
        "prompt_dict": PROJECT_ROOT / "zeroshot/CKEPE_prompt.json",
        "meta_data_path": DATASETS_ROOT / 'finetune',
        "meta_split_path": PROJECT_ROOT / "finetune/data_split",
        "batch_size": 256,
        "num_workers": 8,
        "test_sets": {
            "ptbxl_super_class": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/super_class/ptbxl_super_class_test.csv",
            },
            "ptbxl_sub_class": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/sub_class/ptbxl_sub_class_test.csv",
            },
            "ptbxl_form": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/form/ptbxl_form_test.csv",
            },
            "ptbxl_rhythm": {
                "data_path": "ptbxl",
                "split_path": "ptbxl/rhythm/ptbxl_rhythm_test.csv",
            },
            "icbeb": {
                "data_path": "icbeb",
                "split_path": "icbeb/icbeb_test.csv",
            },
            "chapman": {
                "data_path": "",
                "split_path": "chapman/chapman_test.csv",
            },
        },
    },
}

