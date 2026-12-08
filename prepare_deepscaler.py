import argparse
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

SYSTEM_PROMPT = """
You are a helpful AI assistant solving math problems.

For every request, you should carefully think through the math problem step by step, then provide the final answer.

Steps for Each Request:
1. Think: Provide detailed, step-by-step reasoning, calculations, or derivations.
2. Produce Final Answer: After step-by-step reasoning, output the final answer.

Output Format:
<think>Your thoughts and reasoning</think>
<answer>Final answer</answer>

Important Notes:
1. You must include your reasoning steps inside <think>.
2. You must always output the Final Answer within <answer> after the reasoning steps.
3. You should consistently work through the solution step by step before giving the final answer.
""".strip()

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def clean_answer(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    m = _BOXED_RE.search(s)
    if m:
        s = m.group(1).strip()
    return s.strip() or None


def make_row(question, answer, source, index):
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
        "reward_model": {"ground_truth": answer, "style": "rule"},
        "data_source": source,
        "ability": "MATH",
        "extra_info": {"index": index},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/deepscaler")
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train").shuffle(seed=args.seed)
    n_eval = max(1, int(round(args.holdout_frac * len(ds))))
    train, test = [], []
    for i, raw in enumerate(ds):
        q, a = str(raw.get("problem") or "").strip(), clean_answer(raw.get("answer"))
        if not q or a is None:
            continue
        (test if i < n_eval else train).append(make_row(q, a, "agentica-org/DeepScaleR-Preview-Dataset", str(i)))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train).to_parquet(out / "train.parquet")
    pd.DataFrame(test).to_parquet(out / "test.parquet")
    print(f"train={len(train)} test={len(test)} -> {out}")


if __name__ == "__main__":
    main()
