import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from samrpo.rewards import correctness_score
from samrpo.utils import expand_runs, load_config, parse_overrides, run_name

EXCEED_TOKENS = 4000
DEFAULT_EVAL = {"data_dir": "data/matheval", "max_tokens": 4096, "n_samples": 1, "temperature": 1.0, "top_p": 0.95,
                "benchmarks": ["aime24", "amc23", "math500", "minerva"]}


def evaluate_model(model, label, out_json, data_dir, benchmarks, tp, max_tokens, n_samples, temperature, top_p):
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    llm = LLM(model=model, tensor_parallel_size=tp, dtype="bfloat16", gpu_memory_utilization=0.85,
              trust_remote_code=True, enforce_eager=True)
    if n_samples > 1:
        params = SamplingParams(n=n_samples, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=0)
    else:
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    rows = []
    for bench in benchmarks:
        df = pd.read_parquet(Path(data_dir) / f"{bench}.parquet")
        prompts = [tokenizer.apply_chat_template([{"role": m["role"], "content": m["content"]} for m in p],
                                                 tokenize=False, add_generation_prompt=True) for p in df["prompt"]]
        answers = [r["ground_truth"] for r in df["reward_model"]]
        correct, tokens = 0, []
        for out, answer in zip(llm.generate(prompts, params), answers):
            for o in out.outputs:
                correct += int(correctness_score(o.text, answer))
                tokens.append(len(o.token_ids))
        rows.append({"benchmark": bench, "n": len(answers), "n_samples": n_samples,
                     "accuracy": correct / len(tokens), "mean_tokens": sum(tokens) / len(tokens),
                     "exceed": sum(t > EXCEED_TOKENS for t in tokens) / len(tokens)})
        print(f"{label} {bench}: acc={rows[-1]['accuracy']:.4f} tokens={rows[-1]['mean_tokens']:.0f}", flush=True)
    summary = {"avg_accuracy": sum(r["accuracy"] for r in rows) / len(rows),
               "avg_tokens": sum(r["mean_tokens"] for r in rows) / len(rows),
               "avg_exceed": sum(r["exceed"] for r in rows) / len(rows)}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps({"label": label, "model": model, "benchmarks": rows, "metrics": summary},
                                         indent=2))


def latest_actor(ckpt_dir):
    steps = sorted(Path(ckpt_dir).glob("actor/global_step_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
    return steps[-1] if steps else None


def main():
    p = argparse.ArgumentParser(description="Evaluate trained policies on the external math benchmarks.")
    p.add_argument("--config", help="evaluate every finished run of this config")
    p.add_argument("--model", help="evaluate one model (checkpoint path or Hugging Face id)")
    p.add_argument("--label", help="result name for --model (default: the model name)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an eval setting")
    p.add_argument("--out", default="results")
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--force", action="store_true", help="re-evaluate models whose result file exists")
    p.add_argument("--result", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.result:
        ev = {**DEFAULT_EVAL, **parse_overrides(args.set)}
        evaluate_model(args.model, args.label, args.result, ev["data_dir"], ev["benchmarks"], args.tp,
                       int(ev["max_tokens"]), int(ev["n_samples"]), float(ev["temperature"]), float(ev["top_p"]))
        return

    if args.config:
        cfg = load_config(args.config)
        ev = {**DEFAULT_EVAL, **(cfg.get("eval") or {}), **parse_overrides(args.set)}
        jobs = []
        for run in expand_runs(cfg):
            name = run_name(run)
            ckpt = latest_actor(Path("checkpoints") / cfg["name"] / name)
            if ckpt is None:
                print(f"skip {name} (no checkpoint)")
                continue
            jobs.append((str(ckpt), name, Path(args.out) / cfg["name"] / f"{name}.eval.json"))
    elif args.model:
        ev = {**DEFAULT_EVAL, **parse_overrides(args.set)}
        label = args.label or Path(args.model).name
        jobs = [(args.model, label, Path(args.out) / "base" / f"{label}.eval.json")]
    else:
        raise SystemExit("need --config or --model")

    for model, label, result in jobs:
        if result.exists() and not args.force:
            print(f"skip {label} (done)")
            continue
        cmd = [sys.executable, "-m", "samrpo.evaluate", "--model", model, "--label", label,
               "--result", str(result), "--tp", str(args.tp)]
        for k, v in ev.items():
            cmd += ["--set", f"{k}={json.dumps(v)}"]
        if subprocess.call(cmd) != 0:
            print(f"FAILED {label}", flush=True)


if __name__ == "__main__":
    main()
