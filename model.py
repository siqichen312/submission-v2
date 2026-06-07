"""Submission v1: content NCF + empirical subject-ability prior.

P(correct) = sigmoid( MLP([encode(subject_content), encode(item_content),
                           prior_logit]) / T + b )

The prior (each subject's smoothed mean accuracy per benchmark/condition,
baked into priors.json) is both an MLP input feature and a crash-proof
fallback: if the encoder or MLP is unavailable for any reason, predict()
degrades to the calibrated prior, then to the global mean, then to 0.5.
predict() never raises and always returns a finite float in [0, 1].

Artifacts (produced offline by train.py, shipped in this ZIP):
    priors.json   hierarchical smoothed priors + subject alias map
    ncf_head.pt   MLP state_dict + config
    calib.json    {"T": temperature, "b": bias}
    meta.json     encoder id + feature layout

models.txt declares the encoder so the platform pre-downloads it.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEP = "|||"
CLIP_LO, CLIP_HI = 0.02, 0.98  # cap confidence so one wrong call can't wreck log-loss
USE_LABELED = False            # v2: K=5 label calibration hurt on the leaderboard; off
                               # (kept in code for the ablation; see report)


# ---------------------------------------------------------------------------
# Helpers — MUST stay identical to train.py.
# ---------------------------------------------------------------------------

def to_item_text(benchmark: str, condition: str, content: str) -> str:
    return f"Benchmark: {benchmark}\nCondition: {condition}\nItem: {content}"


def normalize_name(name: str) -> str:
    return (name or "").strip().casefold()


def extract_name(subject_content: str) -> str:
    text = (subject_content or "").strip()
    if not text:
        return ""
    first = text.splitlines()[0].strip()
    if first.lower().startswith("name:"):
        return first.split(":", 1)[1].strip()
    return first


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _clip01(p: float) -> float:
    return min(max(float(p), CLIP_LO), CLIP_HI)


# ---------------------------------------------------------------------------
# Module-level init (runs once at container start).
# ---------------------------------------------------------------------------

def _smoke() -> bool:
    return os.environ.get("PREDICTIVE_EVAL_LOCAL_SMOKE_TEST", "").strip().lower() in {"1", "true", "yes", "on"}


def _load_priors():
    try:
        return json.loads((HERE / "priors.json").read_text())
    except Exception:
        return {"global": 0.5, "by_bench": {}, "by_name": {},
                "by_name_bench": {}, "by_name_bench_cond": {}, "alias": {}}


PRIORS = _load_priors()
GLOBAL_PRIOR = float(PRIORS.get("global", 0.5))

ENCODER = None
MODEL = None
TORCH = None
T_CAL, B_CAL = 1.0, 0.0
BY_BENCH: dict[str, list] = {}  # benchmark -> [T, b] per-benchmark calibration
_subj_cache: dict[str, object] = {}
_item_cache: dict[str, object] = {}


def _build_mlp(in_dim, hidden, dropout):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )


if not _smoke():
    try:
        import torch
        from sentence_transformers import SentenceTransformer

        TORCH = torch
        meta = json.loads((HERE / "meta.json").read_text())
        calib = json.loads((HERE / "calib.json").read_text())
        T_CAL, B_CAL = float(calib.get("T", 1.0)), float(calib.get("b", 0.0))
        BY_BENCH = {k: [float(v[0]), float(v[1])] for k, v in calib.get("by_bench", {}).items()}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ENCODER = SentenceTransformer(meta["encoder"], device=device, local_files_only=True)

        ckpt = torch.load(HERE / "ncf_head.pt", map_location=device)
        MODEL = _build_mlp(**ckpt["config"]).to(device)
        MODEL.load_state_dict(ckpt["state_dict"])
        MODEL.eval()
        print(f"[model_v1] encoder + MLP loaded on {device}.", flush=True)
    except Exception as exc:  # degrade to the prior backbone rather than fail
        print(f"[model_v1] neural path unavailable ({exc}); using prior fallback.", flush=True)
        ENCODER, MODEL = None, None


def prior_lookup(display_name: str, benchmark: str, condition: str) -> float:
    canon = PRIORS["alias"].get(normalize_name(display_name), display_name)
    for key, table in (
        (f"{canon}{SEP}{benchmark}{SEP}{condition}", "by_name_bench_cond"),
        (f"{canon}{SEP}{benchmark}", "by_name_bench"),
        (canon, "by_name"),
        (benchmark, "by_bench"),
    ):
        val = PRIORS.get(table, {}).get(key)
        if val is not None:
            return float(val)
    return GLOBAL_PRIOR


def _encode(text: str, cache: dict):
    vec = cache.get(text)
    if vec is None:
        vec = ENCODER.encode(text, convert_to_numpy=True, normalize_embeddings=False)
        if len(cache) < 20000:
            cache[text] = vec
    return vec


def _model_logit(input: dict, prior_logit: float) -> float:
    """Calibrated logit of the trained model (prior + content correction).

    Falls back to the prior logit when the encoder/MLP is unavailable.
    """
    if ENCODER is None or MODEL is None:
        return prior_logit
    import numpy as np

    u = _encode(input.get("subject_content", ""), _subj_cache)
    item_text = to_item_text(input.get("benchmark", ""), input.get("condition", "none"),
                             input.get("item_content", ""))
    v = _encode(item_text, _item_cache)
    feat = np.concatenate([u, v, np.array([prior_logit], dtype=np.float32)]).astype("float32")
    with TORCH.no_grad():
        x = TORCH.as_tensor(feat, device=next(MODEL.parameters()).device).unsqueeze(0)
        correction = float(MODEL(x).squeeze().item())
    # Residual model + per-benchmark temperature calibration (fallback: global).
    t_cal, b_cal = BY_BENCH.get(input.get("benchmark", ""), (T_CAL, B_CAL))
    return (prior_logit + correction) / t_cal + b_cal


# --- Adaptive-label calibration -------------------------------------------
# Use ALL revealed labels to recalibrate the model with a hierarchical, shrunk
# additive logit bias: a global bias (fit on every labeled pair) plus a
# per-benchmark residual bias. Each term is shrunk toward zero (L2 / pseudo-
# counts) so a handful of noisy labels can't yank predictions around. The model
# is scored on the labeled examples once per round and the result is cached.

_CALIB = None  # {"g": float, "by_bench": {benchmark: float}}


def _fit_bias(zs, ys, lam, iters=30):
    """Scalar b minimizing sum BCE(sigmoid(z+b), y) + lam*b^2 (Newton steps)."""
    if not zs:
        return 0.0
    b = 0.0
    for _ in range(iters):
        grad = 2.0 * lam * b
        hess = 2.0 * lam
        for z, y in zip(zs, ys):
            p = _sigmoid(z + b)
            grad += p - y
            hess += p * (1.0 - p)
        if hess <= 1e-9:
            break
        step = grad / hess
        b -= step
        if abs(step) < 1e-6:
            break
    return max(-3.0, min(3.0, b))


def _compute_label_calibration(labeled) -> dict:
    recs = []  # (benchmark, model_logit, label)
    for d in labeled:
        if "label" not in d:
            continue
        try:
            name = extract_name(d.get("subject_content", ""))
            p_prior = prior_lookup(name, d.get("benchmark", ""), d.get("condition", "none"))
            z = _model_logit(d, _logit(p_prior))
            y = float(d["label"])
            if math.isfinite(z) and y in (0.0, 1.0):
                recs.append((d.get("benchmark", ""), z, y))
        except Exception:
            continue
    if not recs:
        return {"g": 0.0, "by_bench": {}}
    g = _fit_bias([r[1] for r in recs], [r[2] for r in recs], lam=2.0)
    by_bench = {}
    for bench in {r[0] for r in recs}:
        zb = [r[1] + g for r in recs if r[0] == bench]
        yb = [r[2] for r in recs if r[0] == bench]
        if len(zb) >= 2:
            by_bench[bench] = _fit_bias(zb, yb, lam=4.0)
    return {"g": g, "by_bench": by_bench}


def _label_bias_for(input: dict, labeled) -> float:
    global _CALIB
    if not labeled:
        return 0.0
    try:
        if _CALIB is None:
            _CALIB = _compute_label_calibration(labeled)
        b = _CALIB["g"] + _CALIB["by_bench"].get(input.get("benchmark", ""), 0.0)
        return max(-3.0, min(3.0, b))
    except Exception:
        return 0.0


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    """Predicted probability the subject answers the item correctly."""
    try:
        name = extract_name(input.get("subject_content", ""))
        p_prior = prior_lookup(name, input.get("benchmark", ""), input.get("condition", "none"))
    except Exception:
        p_prior = GLOBAL_PRIOR

    try:
        z = _model_logit(input, _logit(p_prior))
    except Exception:
        z = _logit(p_prior)

    if USE_LABELED and labeled:
        z += _label_bias_for(input, labeled)

    p = _sigmoid(z)
    if not math.isfinite(p):
        p = p_prior if math.isfinite(p_prior) else 0.5
    return _clip01(p)
