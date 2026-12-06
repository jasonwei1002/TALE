import os
from typing import Type
import torch
import torch.nn.functional as F
import torch.nn as nn
import pandas as pd
from torch.cuda.amp import autocast as autocast
from torch.cuda.amp import GradScaler as GradScaler
from tqdm import tqdm

def precision_at_k(output: torch.Tensor, target: torch.Tensor, top_k=(1,)):
        ''' Compute the accuracy over the k top predictions for the specified values of k'''
        with torch.no_grad():
            maxk = max(top_k)
            batch_size = target.size(0)

            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))

            res = []
            for k in top_k:
                correct_k = correct[:k].contiguous(
                ).view(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size))
            return res
    
def clip_loss(x, y, temperature=0.07, device='cuda'):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)

    sim = torch.einsum('i d, j d -> i j', x, y) * 1 / temperature

    labels = torch.arange(x.shape[0]).to(device)

    loss_t = F.cross_entropy(sim, labels) 
    loss_i = F.cross_entropy(sim.T, labels) 

    i2t_acc1, i2t_acc5 = precision_at_k(
        sim, labels, top_k=(1, 5))
    t2i_acc1, t2i_acc5 = precision_at_k(
        sim.T, labels, top_k=(1, 5))
    acc1 = (i2t_acc1 + t2i_acc1) / 2.
    acc5 = (i2t_acc5 + t2i_acc5) / 2.

    return (loss_t + loss_i), acc1, acc5


def _jaccard_matrix(labels: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    labels = (labels > 0).to(dtype=torch.float32)
    inter = labels @ labels.T
    row_sum = labels.sum(dim=1, keepdim=True)
    union = row_sum + row_sum.T - inter
    return inter / (union + eps)


def _multi_positive_nce(sim: torch.Tensor,
                        pos_mask: torch.Tensor,
                        soft_neg_mask: torch.Tensor,
                        soft_neg_scale: float,
                        eps: float = 1e-8,
                        pos_agg: str = 'in',
                        pos_weight: torch.Tensor = None) -> torch.Tensor:
    """pos_agg='in': -log(sum_pos p) (positives summed inside the log, the original form);
    'out': -sum_pos q log p with q uniform over positives (SupCon L_out), or q proportional to
    pos_weight (e.g. Jaccard) when given. p uses the soft-negative-weighted denominator."""
    if pos_agg != 'in' or pos_weight is not None:
        w = torch.ones_like(sim)
        w = torch.where(soft_neg_mask, torch.full_like(sim, soft_neg_scale), w)
        logp = sim - torch.logsumexp(sim + torch.log(w), dim=1, keepdim=True)
        q = pos_mask.to(sim.dtype) * (1.0 if pos_weight is None else pos_weight.to(sim.dtype))
        if pos_agg == 'in':
            loss = -torch.logsumexp(logp + torch.log(q), dim=1)
        elif pos_agg == 'out':
            loss = -((q / q.sum(dim=1, keepdim=True)) * logp).sum(dim=1)
        else:
            raise ValueError(pos_agg)
        return loss.mean()
    exp_sim = torch.exp(sim)
    pos_mask_f = pos_mask.to(dtype=exp_sim.dtype)
    soft_neg_mask_f = soft_neg_mask.to(dtype=exp_sim.dtype)
    neg_mask_f = (~pos_mask & ~soft_neg_mask).to(dtype=exp_sim.dtype)

    denom = (exp_sim * (pos_mask_f + neg_mask_f + soft_neg_scale * soft_neg_mask_f)).sum(dim=1)
    num = (exp_sim * pos_mask_f).sum(dim=1)
    loss = -torch.log((num + eps) / (denom + eps))
    return loss.mean()


def clip_loss_jaccard(x,
                      y,
                      labels,
                      temperature=0.07,
                      jaccard_t=0.2,
                      soft_neg_scale=0.5,
                      device='cuda',
                      pos_agg='in',
                      pos_weighting='uniform'):
    # τ=0 means no Jaccard soft-negative → fall back to standard CLIP loss
    if jaccard_t <= 0.0:
        return clip_loss(x, y, temperature=temperature, device=device)

    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)

    sim = torch.einsum('i d, j d -> i j', x, y) * 1 / temperature

    labels = labels.to(device=device)
    jaccard = _jaccard_matrix(labels)
    pos_mask = jaccard >= jaccard_t
    pos_mask.fill_diagonal_(True)
    soft_neg_mask = (jaccard > 0) & (jaccard < jaccard_t)

    if pos_weighting == 'jaccard':      # positives weighted by label overlap; self-pair weight 1
        pw = jaccard.clone()
        pw.fill_diagonal_(1.0)
    elif pos_weighting == 'uniform':
        pw = None
    else:
        raise ValueError(pos_weighting)
    loss_t = _multi_positive_nce(sim, pos_mask, soft_neg_mask, soft_neg_scale, pos_agg=pos_agg, pos_weight=pw)
    loss_i = _multi_positive_nce(sim.T, pos_mask.T, soft_neg_mask.T, soft_neg_scale, pos_agg=pos_agg,
                                 pos_weight=None if pw is None else pw.T)

    diag_labels = torch.arange(x.shape[0]).to(device)
    i2t_acc1, i2t_acc5 = precision_at_k(
        sim, diag_labels, top_k=(1, 5))
    t2i_acc1, t2i_acc5 = precision_at_k(
        sim.T, diag_labels, top_k=(1, 5))
    acc1 = (i2t_acc1 + t2i_acc1) / 2.
    acc5 = (i2t_acc5 + t2i_acc5) / 2.

    return (loss_t + loss_i), acc1, acc5


def local_contrastive_loss(sent_emb, sent_mask, seg_emb, tau2=5.0, tau3=10.0, device='cuda'):
    sent_emb = F.normalize(sent_emb, dim=-1)
    seg_emb = F.normalize(seg_emb, dim=-1)

    sim = torch.einsum('b m d, j k d -> b j m k', sent_emb, seg_emb)
    att = F.softmax(sim / tau2, dim=-1)
    ctx = torch.einsum('b j m k, j k d -> b j m d', att, seg_emb)
    ctx = F.normalize(ctx, dim=-1)

    sent_ctx_sim = torch.einsum('b m d, b j m d -> b j m', sent_emb, ctx)
    if sent_mask is not None:
        mask = sent_mask[:, None, :].to(dtype=sent_ctx_sim.dtype)
        sent_ctx_sim = sent_ctx_sim.masked_fill(mask == 0, float('-inf'))

    local_sim = tau3 * torch.logsumexp(sent_ctx_sim / tau3, dim=-1)
    local_sim = local_sim / tau2

    labels = torch.arange(local_sim.shape[0]).to(device)
    loss_t = F.cross_entropy(local_sim, labels)
    loss_i = F.cross_entropy(local_sim.T, labels)
    return loss_t + loss_i


def gloria_local_loss(img_tokens, text_tokens, text_mask=None,
                          temp1=4.0, temp2=5.0, temp3=10.0, text_chunk=64, eps=1e-8):
    """GLoRIA local loss (word->patch attention, agg='sum'), vectorized: same loss and
    gradients as a per-sample loop over the batch (checked to ~1e-6 relative), ~17x faster
    under fp16 autocast. All (image, text) pairs are processed at once, chunked
    over length-sorted texts to bound memory; |weighted context| is obtained from the
    patch Gram matrix so the D-dim weighted context is never materialized."""
    img = img_tokens.float()                      # (B, P, D)
    txt = text_tokens.float()                     # (B, W, D)
    B, W = txt.shape[0], txt.shape[1]
    if text_mask is None:
        mask = torch.ones(B, W, dtype=torch.bool, device=txt.device)
    else:
        mask = text_mask.clone()
        empty = ~mask.any(1)                      # original: fall back to token 0
        mask[empty, 0] = True
    # sort texts by word count so each text chunk is padded only to its own max,
    # and left-pack valid words; columns are restored to the original order at the end
    nwords = mask.sum(1)
    perm = torch.argsort(nwords)
    wmax = int(nwords.max())
    order = torch.argsort((~mask[perm]).to(torch.int8), dim=1, stable=True)[:, :wmax]
    txt = torch.gather(txt[perm], 1, order.unsqueeze(-1).expand(-1, -1, txt.shape[-1]))
    mask = torch.gather(mask[perm], 1, order)      # (B, Wm), sorted by length
    nwords = nwords[perm]

    gram = img @ img.transpose(1, 2)               # (B, P, P)
    sims = []
    for s in range(0, B, text_chunk):
        wc = int(nwords[min(s + text_chunk, B) - 1])                # longest text in chunk
        t, m = txt[s:s + text_chunk, :wc], mask[s:s + text_chunk, :wc]  # (C, wc, D)
        S = torch.einsum('jpd,iwd->jipw', img, t)                  # (B, C, P, Wm)
        a = S.masked_fill(~m[None, :, None, :], float('-inf')).softmax(-1)  # over words
        a = (a * temp1).softmax(2)                                 # over patches
        num = (a * S).sum(2)                                       # <weighted ctx, word>
        wnorm2 = torch.einsum('jipw,jpq,jiqw->jiw', a, gram, a)    # |weighted ctx|^2
        tnorm = t.norm(dim=-1)                                     # (C, Wm)
        cos = num / (wnorm2.clamp_min(0).sqrt() * tnorm[None]).clamp(min=eps)
        cos = cos.masked_fill(~m[None], float('-inf'))
        sims.append(torch.logsumexp(cos * temp2, dim=-1))          # log sum_w exp(.)
    sim = torch.empty(B, B, device=img.device, dtype=img.dtype)
    sim[:, perm] = torch.cat(sims, 1) * temp3                      # (B img, B txt)
    labels = torch.arange(B, device=sim.device)
    return F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)
