import torch

from verl.utils.torch_functional import masked_whiten

from .common import broadcast, group_norm, groups, score_matrix, weight


def focal(scores, mask, index, dims, gamma=2.0, temperature=1.4, eps=0.01):
    names, mat, w_base = score_matrix(scores, mask, dims)
    grouped = groups(index)
    reward = torch.zeros(mat.size(0), dtype=mat.dtype, device=mat.device)
    w_acc = torch.zeros_like(w_base)
    p_acc = torch.zeros_like(w_base)
    for idxs in grouped.values():
        ii = torch.tensor(idxs, dtype=torch.long, device=mat.device)
        s_g = mat[ii]
        gibbs = torch.softmax((s_g @ w_base) / temperature, dim=0)
        proj = (gibbs.unsqueeze(-1) * s_g).sum(dim=0)
        w_tilde = w_base * torch.clamp(1.0 - proj + eps, min=0.0) ** gamma
        w_focal = w_tilde * (w_base.sum() / (w_tilde.sum() + 1e-12))
        reward[ii] = s_g @ w_focal
        w_acc += w_focal
        p_acc += proj
    token_reward = torch.zeros_like(scores[names[0]])
    lengths = mask.sum(dim=-1).long()
    for i in range(token_reward.size(0)):
        if lengths[i] > 0:
            token_reward[i, lengths[i] - 1] = reward[i]
    n = max(len(grouped), 1)
    diagnostics = {}
    for j, k in enumerate(names):
        diagnostics[f"{k}_weight"] = w_acc[j] / n
        diagnostics[f"{k}_saturation"] = p_acc[j] / n
    return group_norm(token_reward, mask, index), diagnostics


def saw(scores, mask, index, dims, eps=1e-8):
    names = list(dims.keys())
    cvs, advs = [], []
    for k in names:
        seq = (scores[k] * mask).sum(dim=-1)
        sd = seq.std(correction=1) if seq.numel() > 1 else torch.tensor(0.0)
        cvs.append(sd / (seq.mean().abs() + eps))
        advs.append(group_norm(scores[k], mask, index))
    total_cv = sum(cvs) + eps
    total, diagnostics = None, {}
    for j, k in enumerate(names):
        omega = torch.tensor(1.0) if float(total_cv) < eps else len(names) * cvs[j] / total_cv
        term = (omega.detach() * weight(dims[k])) * advs[j]
        total = term if total is None else total + term
        diagnostics[f"{k}_weight"] = omega
    return masked_whiten(total, mask) * mask, diagnostics


def dvao(scores, mask, index, dims, eps=1e-6):
    names, mat, w_base = score_matrix(scores, mask, dims)
    seq_adv = torch.zeros(mat.size(0), dtype=mat.dtype, device=mat.device)
    for idxs in groups(index).values():
        ii = torch.tensor(idxs, dtype=torch.long, device=mat.device)
        s_g = mat[ii]
        mu = s_g.mean(dim=0)
        sigma = s_g.std(dim=0, correction=0) if s_g.size(0) > 1 else torch.zeros_like(mu)
        seq_adv[ii] = ((s_g - mu) * w_base).sum(dim=-1) / ((w_base * sigma).sum() + eps)
    return broadcast(seq_adv, scores[names[0]], mask) * mask, {}


def gd2po(scores, mask, index, dims, mode="hard", tau=0.8, eps=1e-8):
    names, mat, w_base = score_matrix(scores, mask, dims)
    tau = min(max(float(tau), 0.0), 1.0)
    agg = torch.zeros(mat.size(0), dtype=mat.dtype, device=mat.device)
    keep = torch.zeros(mat.size(0), dtype=mat.dtype, device=mat.device)
    for idxs in groups(index).values():
        ii = torch.tensor(idxs, dtype=torch.long, device=mat.device)
        s_g = mat[ii]
        mu = s_g.mean(dim=0)
        sigma = s_g.std(dim=0, correction=0) if s_g.size(0) > 1 else torch.ones_like(mu)
        adv_k = (s_g - mu) / (sigma + 1e-6) * w_base
        conflict = (adv_k > 1e-8).any(dim=-1) & (adv_k < -1e-8).any(dim=-1)
        a_sum = adv_k.sum(dim=-1)
        if mode == "hard":
            delta = (~conflict).to(mat.dtype)
        else:
            snr = a_sum / (adv_k.abs().sum(dim=-1) + eps)
            delta = (~(conflict & (snr.abs() < tau))).to(mat.dtype)
        agg[ii] = delta * delta.mean() * a_sum
        keep[ii] = delta
    token_adv = broadcast(agg, scores[names[0]], mask)
    whiten_mask = keep.unsqueeze(-1) * mask
    if whiten_mask.sum() > 0:
        advantages = masked_whiten(token_adv, whiten_mask) * whiten_mask
    else:
        advantages = torch.zeros_like(token_adv)
    return advantages, {"keep_ratio": keep.mean()}
