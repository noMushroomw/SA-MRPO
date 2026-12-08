import os
import re
import zlib

_FORMAT_RE = re.compile(r"^<think>.*?</think>\n<answer>.*?</answer>$", flags=re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _length_max():
    return int(os.getenv("SAMRPO_LENGTH_MAX", "4000"))


def _length_min():
    raw = os.getenv("SAMRPO_LENGTH_MIN")
    return max(int(raw), 0) if raw is not None else max(_length_max() // 4, 1)


def _length_shape():
    shape = os.getenv("SAMRPO_LENGTH_REWARD", "quadratic").strip().lower()
    if shape not in ("quadratic", "step"):
        raise ValueError(f"SAMRPO_LENGTH_REWARD must be 'quadratic' or 'step', got {shape!r}")
    return shape


def _noise_p():
    return float(os.getenv("SAMRPO_LENGTH_NOISE_P", "0") or 0)


def assistant_span(text):
    if "<|im_start|>assistant" in text:
        return text.split("<|im_start|>assistant", 1)[-1].split("<|im_end|>", 1)[0].strip()
    if "<|start_header_id|>assistant<|end_header_id|>" in text:
        return text.split("<|start_header_id|>assistant<|end_header_id|>", 1)[-1].split("<|eot_id|>", 1)[0].strip()
    return text.strip()


def normalize_answer(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    m = _BOXED_RE.search(s)
    if m:
        s = m.group(1).strip()
    s = re.sub(r"\s+", "", s)
    if not s:
        return None
    n = _NUM_RE.fullmatch(s)
    if n is not None:
        try:
            f = float(n.group(0))
            return str(int(f)) if f.is_integer() else repr(f)
        except ValueError:
            pass
    return s


def format_score(response):
    if not _FORMAT_RE.search(response):
        return 0.0
    if response.count("<answer>") != 1 or response.count("</answer>") != 1:
        return 0.0
    return 1.0


def correctness_score(response, ground_truth):
    gt = normalize_answer(ground_truth)
    pred = normalize_answer(response.split("<answer>")[-1].split("</answer>")[0].strip())
    return 1.0 if gt is not None and pred is not None and pred == gt else 0.0


def length_score(n_tokens):
    if n_tokens is None:
        return 0.0
    hi = _length_max()
    if _length_shape() == "step":
        return 1.0 if int(n_tokens) <= hi else 0.0
    lo = _length_min()
    if hi <= lo:
        return 1.0 if int(n_tokens) <= hi else 0.0
    n = int(n_tokens)
    if n <= lo:
        return 1.0
    if n >= hi:
        return 0.0
    x = (n - lo) / (hi - lo)
    return 1.0 - x * x


def _noise_hit(response, ground_truth):
    p = _noise_p()
    if p <= 0:
        return False
    h = zlib.crc32((str(ground_truth) + response[-128:]).encode("utf-8", "ignore"))
    return (h % 10000) / 10000.0 < p


def compute_score(solution_str, ground_truth, step=0, response_length=None):
    response = assistant_span(solution_str)
    fmt = format_score(response)
    correct = correctness_score(response, ground_truth)
    length = length_score(response_length)
    if _noise_hit(response, ground_truth):
        length = 0.0
    return fmt + correct + length, fmt, correct, length
