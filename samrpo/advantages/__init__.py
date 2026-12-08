from .baselines import dvao, focal, gd2po, saw
from .samrpo import gdpo, samrpo, saturation

__all__ = ["samrpo", "saturation", "gdpo", "focal", "saw", "dvao", "gd2po", "compute", "ESTIMATORS"]

ESTIMATORS = ("gdpo", "samrpo", "focal", "saw", "dvao", "gd2po_hard", "gd2po_snr")


def compute(name, scores, mask, index, cfg, step=0):
    dims = cfg["reward_dims"]
    if name == "gdpo":
        return gdpo(scores, mask, index, dims, cfg.get("gdpo_weight_schedule"), step)
    if name == "samrpo":
        return samrpo(scores, mask, index, dims, float(cfg["samrpo_gamma"]), str(cfg.get("samrpo_rmax", "nominal")))
    if name == "focal":
        return focal(scores, mask, index, dims, float(cfg["focal_gamma"]), float(cfg["focal_temperature"]),
                     float(cfg["focal_eps"]))
    if name == "saw":
        return saw(scores, mask, index, dims, float(cfg["saw_eps"]))
    if name == "dvao":
        return dvao(scores, mask, index, dims, float(cfg["dvao_eps"]))
    if name in ("gd2po_hard", "gd2po_snr"):
        return gd2po(scores, mask, index, dims, name.split("_")[1], float(cfg["gd2po_tau"]), float(cfg["gd2po_eps"]))
    raise NotImplementedError(name)
