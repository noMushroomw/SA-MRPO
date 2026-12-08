import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from prepare_deepscaler import clean_answer, make_row

BENCHMARKS = {
    "aime24": ("Maxwell-Jia/AIME_2024", "train", "Problem", "Answer"),
    "amc23": ("AI-MO/aimo-validation-amc", "train", "problem", "answer"),
    "math500": ("HuggingFaceH4/MATH-500", "test", "problem", "answer"),
    "minerva": ("math-ai/minervamath", "test", "question", "answer"),
    "olympiadbench": ("math-ai/olympiadbench", "test", "question", "final_answer"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/matheval")
    ap.add_argument("--only", nargs="*", default=None, help="subset of benchmarks (default: all five)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (hf_id, split, qf, af) in BENCHMARKS.items():
        if args.only and name not in args.only:
            continue
        rows = []
        for i, raw in enumerate(load_dataset(hf_id, split=split)):
            answer = raw.get(af)
            if isinstance(answer, (list, tuple)):
                if len(answer) != 1:
                    continue
                answer = answer[0]
            q, a = str(raw.get(qf) or "").strip(), clean_answer(answer)
            if q and a is not None:
                rows.append(make_row(q, a, name, f"{name}-{i}"))
        pd.DataFrame(rows).to_parquet(out / f"{name}.parquet")
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
