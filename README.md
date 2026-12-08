# Learn What's Left, Not What's Mastered: Saturation-Aware Advantage Reweighting for Multi-Reward Policy Optimization

Official code for the paper *Learn What's Left, Not What's Mastered: Saturation-Aware Advantage Reweighting for Multi-Reward Policy Optimization* (SA-MRPO).

[BibTeX](#citation)

## What this repository delivers

When a policy is trained on several rewards at once, objectives saturate at different times. Once an objective is close to its upper bound, its group-normalized advantage still has unit scale, so it keeps competing for the update with objectives that have plenty left to learn. SA-MRPO standardizes each objective within its rollout group, as GDPO does, and scales the contribution of each objective by how much of its attainable range the current batch has not yet reached.

For objective k with prescribed bounds [r_min, r_max] and batch mean reward r̄,

$$
s_k = \frac{\bar r_k - r_{\min,k}}{r_{\max,k} - r_{\min,k}}, \qquad
\tilde w_k = w_k \, (1 - s_k)^{\gamma}, \qquad
\tilde A^{(i,j)} = \sum_k \tilde w_k \, \frac{r_k^{(i,j)} - \mu_k^{(i)}}{\sigma_k^{(i)}},
$$

where μ and σ are the mean and population standard deviation of group i. The aggregate advantage is then standardized over the batch. With γ = 0 the method is exactly GDPO; with a single objective it is GRPO.

The code contains SA-MRPO, the baselines of the paper, and every experiment that was run with this code:

| Estimator | Paper | Function |
|---|---|---|
| SA-MRPO | Section 4 | `samrpo.advantages.samrpo` |
| GDPO (γ = 0, optional static weights or a two-stage weight schedule) | Section 5 | `samrpo.advantages.gdpo` |
| Focal Reward, adapted to pointwise rewards | Appendix B.3 | `samrpo.advantages.focal` |
| SAW | Appendix B.3 | `samrpo.advantages.saw` |
| DVAO | Appendix B.3 | `samrpo.advantages.dvao` |
| GD²PO (hard mask / SNR mask) | Appendix B.3 | `samrpo.advantages.gd2po` |

GRPO is verl's built-in estimator. The rewards (correctness, length, format, and the corrupted length reward of Appendix C.2) are in `samrpo/rewards/math.py`.

## Quick start

Every estimator takes per-objective token-level scores, the response mask and the group index, and returns the advantages and a dictionary of diagnostics:

```python
from samrpo.advantages import samrpo

dims = {"correctness": {"weight": 1.0, "min": 0.0, "max": 1.0},
        "length": {"weight": 1.0, "min": 0.0, "max": 1.0}}
advantages, diag = samrpo(scores, response_mask, uid, dims, gamma=0.75)
diag["length_weight"], diag["length_saturation"]
```

Inside verl, the estimator is selected with `algorithm.adv_estimator=samrpo`, the exponent with `algorithm.samrpo_gamma`, and the objectives and their bounds with `algorithm.reward_dims`. The adjusted weight and saturation of every objective are logged at each step as `samrpo/<objective>_weight` and `samrpo/<objective>_saturation`.

`algorithm.samrpo_rmax=batch` replaces each upper bound by the best reward attained in the current batch, r_max,eff = min(r_max, max_i r_i). This is identical to the default whenever some response reaches the nominal maximum, and it protects against an objective whose nominal maximum cannot be attained (see `unattainable_bound.yaml`).

## Installation

Python 3.10 and CUDA 12.1. The repository does not vendor a training framework: `install.sh` fetches the verl-based implementation released with GDPO at a pinned commit and applies `patches/verl_gdpo.patch`, which routes advantage computation and reward scoring to this package, seeds the data order, logs the saturation weights, and saves the final checkpoint.

```bash
conda create -n samrpo python=3.10 -y && conda activate samrpo
bash install.sh
```

Pinned versions: `torch==2.4.0`, `vllm==0.6.3`, `transformers==4.47.1`, `flash-attn==2.6.3` (full list in `requirements.txt`).

## Data

```bash
python prepare_deepscaler.py
python prepare_matheval.py
```

`prepare_deepscaler.py` holds out 5% of DeepScaleR-Preview for evaluation (38,293 training and 2,016 held-out problems) in `data/deepscaler/`. `prepare_matheval.py` writes AIME24, AMC23, MATH500, Minerva and OlympiadBench in the training prompt format to `data/matheval/`.

## Repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── install.sh
├── setup.py
├── prepare_deepscaler.py
├── prepare_matheval.py
├── patches/
│   └── verl_gdpo.patch
└── samrpo/
    ├── train.py
    ├── evaluate.py
    ├── summarize.py
    ├── configs/
    ├── advantages/
    │   ├── samrpo.py
    │   ├── baselines.py
    │   └── common.py
    ├── rewards/
    │   └── math.py
    └── utils/
        ├── config.py
        └── logs.py
```

## Conventions

The objectives are named `correctness`, `length` and `format`, and every reward has prescribed bounds [0, 1] (`bounds` in a config changes the upper bound used for saturation only, not the reward). `weights` sets the base weights w_k, which are 1 for every active objective in all reported runs except the static-weight baselines. Saturation is measured on the batch of the current step before group normalization, and the adjusted weights describe the aggregation before the final batch standardization, so only their ratios affect the update. "Correctness" in the training results is the mean exact-match reward on the 2,016 held-out DeepScaleR problems with greedy decoding; external accuracy is reported separately by `samrpo.evaluate`.

## Citation

```bibtex
@misc{samrpo2027,
  title     = {Learn What's Left, Not What's Mastered: Saturation-Aware Advantage Reweighting for Multi-Reward Policy Optimization},
  author    = {Anonymous},
  year      = {2027}
}
```

## License

Released under the Apache License 2.0, the license of verl and of the GDPO code that the patch modifies. See `LICENSE`.

## Acknowledgements

Training runs on [verl](https://github.com/volcengine/verl) through the implementation released with [GDPO](https://github.com/NVlabs/GDPO), with rollouts generated by [vLLM](https://github.com/vllm-project/vllm). Training data come from [DeepScaleR-Preview](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset). The baselines follow Focal Reward (arXiv:2605.26579), SAW (arXiv:2606.07705), DVAO (arXiv:2605.25604) and GD²PO (arXiv:2606.16771).
