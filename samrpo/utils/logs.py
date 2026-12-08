import csv
import re

_PAIR = re.compile(r"([A-Za-z_][\w/\-.]*):(-?[0-9][0-9.eE+-]*)")


def step_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "step:" in line:
                pairs = dict((k, float(v)) for k, v in _PAIR.findall(line))
                if "step" in pairs:
                    yield pairs


def short(key):
    if key.startswith("val/"):
        return key.split("/")[1]
    return key


def final_metrics(path):
    last = None
    for pairs in step_lines(path):
        if any(k.startswith("val/") for k in pairs):
            last = pairs
    if last is None:
        return None
    return {short(k): v for k, v in last.items() if k.startswith("val/") or k.endswith(("_weight", "_saturation"))
            or k == "step"}


def write_steps_csv(log_path, csv_path):
    rows = list(step_lines(log_path))
    if not rows:
        return 0
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return len(rows)
