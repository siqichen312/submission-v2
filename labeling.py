"""Adaptive labeling for submission v1: prior-based uncertainty sampling.

We request labels for the pairs the model is least sure about. Uncertainty is
measured from the same baked-in prior the model uses, so acquisition_function()
is lightweight (a JSON lookup, no encoder) and cannot crash the round.

Score = -|p_prior - 0.5|  ->  highest (closest to 0) for p_prior near 0.5.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEP = "|||"


def _load_priors():
    try:
        return json.loads((HERE / "priors.json").read_text())
    except Exception:
        return {"global": 0.5, "by_bench": {}, "by_name": {},
                "by_name_bench": {}, "by_name_bench_cond": {}, "alias": {}}


PRIORS = _load_priors()
GLOBAL_PRIOR = float(PRIORS.get("global", 0.5))


def _normalize_name(name: str) -> str:
    return (name or "").strip().casefold()


def _extract_name(subject_content: str) -> str:
    text = (subject_content or "").strip()
    if not text:
        return ""
    first = text.splitlines()[0].strip()
    if first.lower().startswith("name:"):
        return first.split(":", 1)[1].strip()
    return first


def _prior_lookup(display_name: str, benchmark: str, condition: str) -> float:
    canon = PRIORS["alias"].get(_normalize_name(display_name), display_name)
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


def acquisition_function(input: dict) -> float:
    """Higher = more desired. Most uncertain (prior nearest 0.5) scores highest."""
    try:
        name = _extract_name(input.get("subject_content", ""))
        p = _prior_lookup(name, input.get("benchmark", ""), input.get("condition", "none"))
    except Exception:
        p = GLOBAL_PRIOR
    return -abs(p - 0.5)
