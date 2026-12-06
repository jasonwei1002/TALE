"""Helpers for word->patch attention maps of a trained TALE model (used by
plot_beat_aligned_attention.py)."""

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT / "utils"))
sys.path.append(str(PROJECT_ROOT / "finetune"))

from finetune_dataset import ECGDataset  # noqa: F401  (re-exported)
from utils_builder import ECGCLIP

TEMP1 = 4.0  # attention temperature of L_local (trainer.local_temp1)

_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "with",
    "by",
    "from",
    "as",
    "it",
    "its",
    "that",
    "this",
    "be",
    "has",
    "have",
    "had",
    "not",
    "no",
    "but",
    "if",
    ",",
    ".",
    ";",
    ":",
    "-",
    "(",
    ")",
    "/",
    "type",
    "related",
    "i",
    "ii",
    "non",
    "specific",
    "specifc",
    "abnormal",
    "normal",
    "associated",
    "including",
    "without",
    "due",
    "other",
    "also",
    "patient",
    "rhythm",
    "node",
    "standing",
}


def load_model(ckpt_path: str, device: str) -> ECGCLIP:
    """Load a full TALE checkpoint (``*_ckpt.pth``) into ECGCLIP (ViT-S backbone)."""
    network_config = {
        "ecg_model": "vit_small",
        "num_leads": 12,
        "text_model": "ncbi/MedCPT-Query-Encoder",
        "free_layers": 12,
        "feature_dim": 768,
        "projection_head": {"mlp_hidden_size": 256, "projection_size": 256},
        "use_jepa_init": False,  # all weights come from the checkpoint
    }
    model = ECGCLIP(network_config)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = {
        k.replace("module.", ""): v for k, v in ckpt.items()
    }  # strip the DDP prefix
    res = model.load_state_dict(state_dict, strict=False)
    assert not res.missing_keys, f"missing keys: {res.missing_keys[:5]}"
    return model.to(device).eval()


def extract_attention(model: ECGCLIP, ecg: torch.Tensor, text: str, device: str):
    """Word->patch attention for one ECG-text pair.

    Returns ``attn_map`` [num_words, num_patches] (softmax over patches, temperature
    TEMP1, as the attention step of the local loss) and the valid word-piece tokens.
    """
    model.eval()
    with torch.no_grad():
        ecg = ecg.unsqueeze(0).to(device)  # [1, 12, 5000]
        ecg_tokens = model.get_local_ecg_token_emb(ecg)  # [1, N_patches, 256]
        tokenized = model._tokenize([text])
        input_ids = tokenized.input_ids.to(device)
        attention_mask = tokenized.attention_mask.to(device)
        text_tokens, text_mask = model.get_text_token_emb(
            input_ids, attention_mask, return_mask=True
        )  # [1, L, 256], [1, L]

        tokens = model.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
        mask = text_mask[0].cpu().numpy().astype(bool)
        valid_tokens = [t for t, m in zip(tokens, mask) if m]

        patches = ecg_tokens.squeeze(0)  # [N_patches, dim]
        words = text_tokens[0, mask, :].T  # [dim, N_words]
        attn = torch.softmax(TEMP1 * (patches @ words), dim=0).T  # [N_words, N_patches]
    return attn.cpu().numpy(), valid_tokens


def fix_hyphenated_words(attn_map: np.ndarray, tokens: list):
    """Merge ``word - word`` token triples back into one hyphenated word (mean attention)."""
    out_attn, out_tokens = [], []
    i = 0
    while i < len(tokens):
        if (
            i + 2 < len(tokens)
            and tokens[i + 1] == "-"
            and not tokens[i].startswith("##")
            and not tokens[i + 2].startswith("##")
        ):
            out_tokens.append(tokens[i] + "-" + tokens[i + 2])
            out_attn.append(np.mean(attn_map[[i, i + 1, i + 2]], axis=0))
            i += 3
        else:
            out_tokens.append(tokens[i])
            out_attn.append(attn_map[i])
            i += 1
    return np.stack(out_attn, axis=0), out_tokens


def merge_subwords(attn_map: np.ndarray, tokens: list):
    """Merge WordPiece sub-tokens (``##...``) into words (mean attention)."""
    merged_attn, merged_labels = [], []
    parts, attns = [], []
    for i, token in enumerate(tokens):
        if token.startswith("##"):
            parts.append(token[2:])
            attns.append(attn_map[i])
        else:
            if parts:
                merged_labels.append("".join(parts))
                merged_attn.append(np.mean(attns, axis=0))
            parts, attns = [token], [attn_map[i]]
    if parts:
        merged_labels.append("".join(parts))
        merged_attn.append(np.mean(attns, axis=0))
    return np.stack(merged_attn, axis=0), merged_labels


def deduplicate_words(attn_map: np.ndarray, word_labels: list):
    """Average the attention of repeated words (case-insensitive); keeps first-seen order."""
    groups = OrderedDict()
    for i, word in enumerate(word_labels):
        groups.setdefault(word.lower().strip(), []).append(i)
    merged_attn = [np.mean(attn_map[idx], axis=0) for idx in groups.values()]
    merged_labels = [word_labels[idx[0]] for idx in groups.values()]
    return np.stack(merged_attn, axis=0), merged_labels
