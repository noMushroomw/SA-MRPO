import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

IGNORE = {"seed", "name_keys", "data_dir", "ppo_max_tokens", "rollout_gpu_util", "max_num_seqs", "n_gpus"}
TRAIN_KEYS = ("test_correctness", "test_length", "test_format")
EVAL_KEYS = ("avg_accuracy", "avg_tokens", "avg_exceed")


def load(result_dir):
    runs = {}
    for f in sorted(Path(result_dir).glob("*.json")):
        name = f.name[:-len(".eval.json")] if f.name.endswith(".eval.json") else f.stem
        r = runs.setdefault(name, {"config": {}, "metrics": {}})
        data = json.loads(f.read_text())
        if f.name.endswith(".eval.json"):
            r["metrics"].update({k: v for k, v in data["metrics"].items() if k in EVAL_KEYS})
            for b in data["benchmarks"]:
                r["metrics"][b["benchmark"]] = b["accuracy"]
        else:
            r["config"] = data["config"]
            r["metrics"].update({k: v for k, v in data["metrics"].items() if k in TRAIN_KEYS})
    return [r for r in runs.values() if r["config"]]


def main():
    p = argparse.ArgumentParser(description="One row per configuration, averaged over seeds.")
    p.add_argument("result_dir")
    p.add_argument("--csv", default=None, help="also write the table to this CSV file")
    p.add_argument("--ddof", type=int, default=1, help="1: sample standard deviation (as in the paper)")
    args = p.parse_args()

    runs = load(args.result_dir)
    if not runs:
        raise SystemExit(f"no finished runs in {args.result_dir}")
    varying = sorted(k for k in set().union(*(r["config"] for r in runs)) - IGNORE
                     if len({json.dumps(r["config"].get(k), sort_keys=True) for r in runs}) > 1)
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(json.dumps(r["config"].get(k), sort_keys=True) for k in varying)].append(r["metrics"])
    metric_keys = list(dict.fromkeys(k for r in runs for k in r["metrics"]))
    header = varying + ["n"] + metric_keys
    rows = []
    for key, ms in groups.items():
        row = [json.loads(v) for v in key] + [len(ms)]
        for k in metric_keys:
            vals = np.array([m[k] for m in ms if m.get(k) is not None], dtype=float)
            if len(vals) == 0:
                row.append("")
            elif len(vals) == 1:
                row.append(f"{vals[0]:.4g}")
            else:
                row.append(f"{vals.mean():.4g} ± {vals.std(ddof=args.ddof):.2g} (n={len(vals)})")
        rows.append(row)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for line in [header] + rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)))
    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header] + rows)


if __name__ == "__main__":
    main()
