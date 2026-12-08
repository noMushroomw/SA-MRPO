import argparse
import copy
import itertools

import yaml

NEUTRAL = {"name_keys", "data_dir", "ppo_max_tokens", "rollout_gpu_util", "max_num_seqs", "n_gpus"}
SHORT = {"algo": "", "gamma": "g", "seed": "s", "length_noise_p": "p", "rmax": "rmax", "objectives": "obj", "weight_schedule": "sched", "length_reward": "len-"}


def _value(text):
    return yaml.safe_load(text)


def parse_overrides(items):
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = _value(value)
    return out


def load_config(path, overrides=()):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("name", path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].rsplit(".", 1)[0])
    cfg.setdefault("base", {})
    cfg["overrides"] = parse_overrides(overrides)
    return cfg


def expand_runs(cfg):
    base = cfg.get("base", {})
    grid = cfg.get("grid") or {}
    runs = cfg.get("runs") or [{}]
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys))) if keys else [()]
    out = []
    for run in runs:
        for combo in combos:
            c = copy.deepcopy(base)
            c.update(dict(zip(keys, combo)))
            c.update(copy.deepcopy(run))
            c.update(cfg.get("overrides", {}))
            if c not in out:
                out.append(c)
    return out


def _fmt(key, value):
    tag = SHORT.get(key, key)
    if isinstance(value, bool):
        return tag if value else f"no_{tag}"
    if isinstance(value, float):
        return f"{tag}{value:g}"
    if isinstance(value, (list, tuple)):
        return tag + "-".join(str(v) for v in value)
    if isinstance(value, dict):
        return "-".join(f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}" for k, v in sorted(value.items()))
    if isinstance(value, str) and key in ("algo",):
        return value
    return f"{tag}{value}"


def run_name(run, overrides=None):
    keys = list(run.get("name_keys") or [])
    keys += sorted(k for k in (overrides or {}) if k not in keys and k not in NEUTRAL)
    parts = [_fmt(k, run[k]) for k in keys if k in run and run[k] is not None]
    return "_".join(parts).replace("/", "-").replace(":", "-").replace(" ", "")


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML file in samrpo/configs/")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting of every run (repeatable)")
    p.add_argument("--out", default="results", help="output root (default: results/)")
    p.add_argument("--only", type=int, default=None, help="run only the run with this index")
    p.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    p.add_argument("--force", action="store_true", help="rerun runs whose result file exists")
    return p
