import torch

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def weight(cfg):
    return float(cfg.get("weight", 1.0)) if cfg is not None else 1.0


def group_norm(token_scores, mask, index):
    advantages, _ = compute_grpo_outcome_advantage(token_level_rewards=token_scores, eos_mask=mask, index=index)
    return advantages


def batch_norm(advantages, mask, delta=1e-6):
    counts = mask.sum(dim=-1).clamp(min=1)
    seq = (advantages * mask).sum(dim=-1) / counts
    seq = (seq - seq.mean()) / (seq.std(correction=0) + delta)
    return seq.unsqueeze(-1) * mask


def groups(index):
    out = {}
    for i in range(len(index)):
        out.setdefault(index[i], []).append(i)
    return out


def score_matrix(scores, mask, dims):
    names = list(dims.keys())
    mat = torch.stack([(scores[k] * mask).sum(dim=-1) for k in names], dim=-1)
    w = torch.tensor([weight(dims[k]) for k in names], dtype=mat.dtype, device=mat.device)
    return names, mat, w


def broadcast(seq_values, template, mask):
    out = torch.zeros_like(template)
    lengths = mask.sum(dim=-1).long()
    for i in range(out.size(0)):
        if lengths[i] > 0:
            out[i, :lengths[i]] = seq_values[i]
    return out
