import json
import os
import subprocess
import sys
from pathlib import Path

from samrpo.utils import expand_runs, final_metrics, load_config, parse_args, run_name, write_steps_csv

DEFAULTS = {
    "algo": "samrpo",
    "gamma": 0.75,
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "seed": 43,
    "n_gpus": 4,
    "objectives": ["correctness", "length"],
    "weights": {},
    "bounds": {},
    "rmax": "nominal",
    "weight_schedule": None,
    "focal_temperature": 1.4,
    "length_reward": "quadratic",
    "length_min": None,
    "length_max": 4000,
    "length_noise_p": 0.0,
    "kl_coef": 0.001,
    "data_dir": "data/deepscaler",
    "rollout_gpu_util": None,
    "max_num_seqs": None,
    "ppo_max_tokens": None,
}


def _num(x):
    return str(float(x))


def resolve(run):
    c = dict(DEFAULTS)
    c.update(run)
    r1 = "R1-Distill" in c["model"]
    if c["rollout_gpu_util"] is None:
        c["rollout_gpu_util"] = 0.55 if r1 else 0.35
    if c["max_num_seqs"] is None:
        c["max_num_seqs"] = 48 if r1 else 1024
    if c["ppo_max_tokens"] is None:
        c["ppo_max_tokens"] = 12288 if r1 else 16384
    return c


def reward_dims(c):
    dims = []
    for obj in c["objectives"]:
        w = c["weights"].get(obj, 1.0)
        hi = c["bounds"].get(obj, 1.0)
        dims.append(f"{obj}:{{weight:{_num(w)},min:0.0,max:{_num(hi)}}}")
    return "{" + ",".join(dims) + "}"


def environment(c):
    env = dict(os.environ)
    env.update({
        "VLLM_ATTENTION_BACKEND": "XFORMERS",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "SAMRPO_LENGTH_MAX": str(int(c["length_max"])),
        "SAMRPO_LENGTH_REWARD": str(c["length_reward"]),
    })
    if c["length_min"] is not None:
        env["SAMRPO_LENGTH_MIN"] = str(int(c["length_min"]))
    else:
        env.pop("SAMRPO_LENGTH_MIN", None)
    if float(c["length_noise_p"]) > 0:
        env["SAMRPO_LENGTH_NOISE_P"] = str(float(c["length_noise_p"]))
    else:
        env.pop("SAMRPO_LENGTH_NOISE_P", None)
    return env


def command(c, name, ckpt_dir):
    args = [
        f"algorithm.adv_estimator={c['algo']}",
        f"algorithm.reward_dims={reward_dims(c)}",
        f"algorithm.samrpo_gamma={c['gamma']}",
        f"algorithm.samrpo_rmax={c['rmax']}",
        f"algorithm.focal_temperature={c['focal_temperature']}",
        f"algorithm.kl_ctrl.kl_coef={c['kl_coef']}",
        f"data.shuffle_seed={c['seed']}",
        f"data.train_files={c['data_dir']}/train.parquet",
        f"data.val_files={c['data_dir']}/test.parquet",
        "data.train_batch_size=256",
        "data.val_batch_size=256",
        "data.max_prompt_length=1024",
        "data.max_response_length=4096",
        f"actor_rollout_ref.model.path={c['model']}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.ppo_mini_batch_size=64",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={c['ppo_max_tokens']}",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",
        "actor_rollout_ref.actor.fsdp_config.grad_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.n=4",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={c['rollout_gpu_util']}",
        f"actor_rollout_ref.rollout.max_num_seqs={c['max_num_seqs']}",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "trainer.critic_warmup=0",
        "trainer.logger=[console]",
        "trainer.project_name=samrpo",
        f"trainer.experiment_name={name}",
        f"trainer.default_local_dir={ckpt_dir}",
        f"trainer.n_gpus_per_node={c['n_gpus']}",
        "trainer.nnodes=1",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.total_epochs=1",
    ]
    if c["weight_schedule"]:
        args.append(f"algorithm.gdpo_weight_schedule='{c['weight_schedule']}'")
    return [sys.executable, "-u", "-m", "verl.trainer.main_ppo"] + args


def main():
    args = parse_args("Train every run of a config with verl.").parse_args()
    cfg = load_config(args.config, args.set)
    runs = expand_runs(cfg)
    out = Path(args.out) / cfg["name"]
    ckpt_root = Path("checkpoints") / cfg["name"]
    for i, run in enumerate(runs):
        if args.only is not None and i != args.only:
            continue
        c = resolve(run)
        name = run_name(run, cfg["overrides"])
        result = out / f"{name}.json"
        if args.dry_run:
            print(f"[{i}] {name}  {'(done)' if result.exists() else ''}")
            continue
        if result.exists() and not args.force:
            print(f"skip {name} (done)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        log = out / f"{name}.log"
        print(f"[{i}/{len(runs)}] {name}", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen(command(c, name, ckpt_root / name), env=environment(c),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
            rc = proc.wait()
        if rc != 0:
            print(f"FAILED {name} (exit {rc}), log: {log}", flush=True)
            continue
        write_steps_csv(log, out / f"{name}.steps.csv")
        metrics = final_metrics(log) or {}
        result.write_text(json.dumps({"name": name, "config": c, "checkpoint": str(ckpt_root / name),
                                      "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
