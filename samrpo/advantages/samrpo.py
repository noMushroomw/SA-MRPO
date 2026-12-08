import torch

from .common import batch_norm, group_norm, weight


def saturation(seq_reward, r_min, r_max, rmax="nominal", eps=1e-8):
    r_min = torch.tensor(float(r_min), device=seq_reward.device, dtype=seq_reward.dtype)
    r_max = torch.tensor(float(r_max), device=seq_reward.device, dtype=seq_reward.dtype)
    if rmax == "batch":
        r_max = torch.minimum(r_max, seq_reward.max())
    return torch.clamp((seq_reward.mean() - r_min) / (r_max - r_min + eps), 0.0, 1.0)


def samrpo(scores, mask, index, dims, gamma, rmax="nominal"):
    total, diagnostics = None, {}
    for k, cfg in dims.items():
        s = saturation((scores[k] * mask).sum(dim=-1), cfg["min"], cfg["max"], rmax)
        w = torch.tensor(weight(cfg), device=s.device, dtype=s.dtype) * torch.pow(1.0 - s, gamma)
        term = w * group_norm(scores[k], mask, index)
        total = term if total is None else total + term
        diagnostics[f"{k}_weight"] = w
        diagnostics[f"{k}_saturation"] = s
    return batch_norm(total, mask), diagnostics


def scheduled_weights(dims, schedule, step):
    if not schedule:
        return dims, {}
    name, before, switch, after = str(schedule).split(":")
    w = float(before) if int(step) < int(switch) else float(after)
    out = {k: dict(v or {}) for k, v in dims.items()}
    out[name]["weight"] = w
    return out, {f"{name}_weight": torch.tensor(w)}


def gdpo(scores, mask, index, dims, schedule=None, step=0):
    dims, diagnostics = scheduled_weights(dims, schedule, step)
    total = None
    for k, cfg in dims.items():
        term = weight(cfg) * group_norm(scores[k], mask, index)
        total = term if total is None else total + term
    return batch_norm(total, mask), diagnostics
