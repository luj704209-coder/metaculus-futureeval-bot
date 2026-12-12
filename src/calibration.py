"""Mathematical calibration, pooling, and Metaculus-compliant CDF standardization."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from scipy.special import logit, expit
from scipy.stats import norm, t as student_t


DEFAULT_CLIP_LOW = 0.012
DEFAULT_CLIP_HIGH = 0.988


def clip_prob(p: float, low: float = DEFAULT_CLIP_LOW, high: float = DEFAULT_CLIP_HIGH) -> float:
    """Clamp probability away from 0/1 to protect proper log / spot-peer scores."""
    if not math.isfinite(p):
        return 0.5
    return max(low, min(high, float(p)))


def pool_binary_probabilities(
    probs: Sequence[float],
    weights: Sequence[float] | None = None,
    extremize_alpha: float = 1.15,
    market_prior: float | None = None,
    market_weight: float = 0.35,
    clip_low: float = DEFAULT_CLIP_LOW,
    clip_high: float = DEFAULT_CLIP_HIGH,
) -> float:
    """
    Pool binary forecasts in log-odds (logit) space, optionally anchor to a
    liquid external prediction market prior, apply gentle extremizing, and clip.
    """
    clean = [clip_prob(p, 0.002, 0.998) for p in probs if math.isfinite(p)]
    if not clean:
        base = clip_prob(market_prior, clip_low, clip_high) if market_prior is not None else 0.5
        return round(base, 4)

    if weights is None or len(weights) != len(clean):
        w = np.ones(len(clean), dtype=float) / len(clean)
    else:
        w = np.asarray(weights, dtype=float)
        w = np.maximum(w, 0.0)
        s = float(w.sum())
        w = (w / s) if s > 0 else (np.ones(len(clean), dtype=float) / len(clean))

    logits = logit(np.asarray(clean, dtype=float))
    pooled_logit = float(np.dot(w, logits)) * extremize_alpha

    if market_prior is not None and math.isfinite(market_prior) and 0.001 < market_prior < 0.999:
        mw = max(0.0, min(0.85, float(market_weight)))
        mkt_logit = float(logit(clip_prob(market_prior, 0.005, 0.995)))
        pooled_logit = (1.0 - mw) * pooled_logit + mw * mkt_logit

    return round(clip_prob(float(expit(pooled_logit)), clip_low, clip_high), 4)


def pool_multiple_choice(
    distributions: Sequence[dict[str, float]],
    options: Sequence[str],
    dirichlet_alpha: float = 0.015,
    temperature: float = 1.0,
) -> dict[str, float]:
    """
    Logarithmic (geometric) opinion pool across multiple-choice distributions
    with Dirichlet smoothing so no option has zero probability.
    """
    opts = list(options)
    if not opts:
        raise ValueError("options must not be empty")
    k = len(opts)

    if not distributions:
        u = 1.0 / k
        res = {opt: round(u, 6) for opt in opts}
        res[opts[0]] = round(1.0 - sum(res[o] for o in opts[1:]), 6)
        return res

    log_scores = np.zeros(k, dtype=float)
    valid = 0
    for dist in distributions:
        vec = np.array([max(1e-5, float(dist.get(o, 1e-5))) for o in opts], dtype=float)
        s = float(vec.sum())
        if s <= 0:
            continue
        vec /= s
        log_scores += np.log(vec)
        valid += 1

    if valid == 0:
        return pool_multiple_choice([], opts)

    avg_log = (log_scores / valid) * temperature
    avg_log -= np.max(avg_log)
    raw = np.exp(avg_log)
    raw /= float(raw.sum())

    # Smooth with uniform Dirichlet prior to guard log score against surprise winners
    smoothed = (1.0 - dirichlet_alpha) * raw + dirichlet_alpha * (1.0 / k)
    smoothed = np.maximum(smoothed, 0.002)
    smoothed /= float(smoothed.sum())

    rounded = [round(float(v), 5) for v in smoothed]
    diff = round(1.0 - sum(rounded), 5)
    max_idx = int(np.argmax(rounded))
    rounded[max_idx] = round(rounded[max_idx] + diff, 5)
    return dict(zip(opts, rounded))


def standardize_cdf(
    raw_cdf: Sequence[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    inbound_outcome_count: int | None = None,
) -> list[float]:
    """
    Standardize a continuous/discrete CDF to satisfy Metaculus server validation:
    - Exact boundary behavior (0.0 if closed lower, 1.0 if closed upper).
    - Minimum step increase (>= 0.01 / inbound_count).
    - Maximum PMF bucket cap (0.2 * 200 / inbound_count, capped at 0.59).
    - Monotonicity in [0, 1].
    """
    n = len(raw_cdf)
    if n < 2:
        raise ValueError(f"CDF must have at least 2 points, got {n}")

    inbound = inbound_outcome_count if (inbound_outcome_count and inbound_outcome_count > 0) else (n - 1)
    cdf = np.asarray(raw_cdf, dtype=float)
    cdf = np.nan_to_num(cdf, nan=0.5, posinf=1.0, neginf=0.0)
    cdf = np.clip(cdf, 0.0, 1.0)
    cdf = np.maximum.accumulate(cdf)

    scale_lower = 0.0 if open_lower_bound else float(cdf[0])
    scale_upper = 1.0 if open_upper_bound else float(cdf[-1])
    span = scale_upper - scale_lower
    if span <= 1e-6:
        cdf = np.linspace(0.02 if open_lower_bound else 0.0, 0.98 if open_upper_bound else 1.0, n)
        scale_lower = 0.0 if open_lower_bound else float(cdf[0])
        scale_upper = 1.0 if open_upper_bound else float(cdf[-1])
        span = max(1e-6, scale_upper - scale_lower)

    rescaled = np.clip((cdf - scale_lower) / span, 0.0, 1.0)
    locs = np.linspace(0.0, 1.0, n)

    if open_lower_bound and open_upper_bound:
        out = 0.988 * rescaled + 0.01 * locs + 0.001
    elif (not open_lower_bound) and open_upper_bound:
        out = 0.989 * rescaled + 0.01 * locs + 0.001
        out[0] = 0.0
    elif open_lower_bound and (not open_upper_bound):
        out = 0.989 * rescaled + 0.01 * locs
        out[-1] = 1.0
    else:
        out = 0.99 * rescaled + 0.01 * locs
        out[0] = 0.0
        out[-1] = 1.0

    # Enforce strict min step & max bucket PMF cap iteratively
    min_step = max(5.5e-5, 0.01 / max(1, inbound))
    max_pmf = min(0.58, max(0.19, 0.195 * (200.0 / max(1, inbound))))

    # Clamp bucket PMFs while preserving open/closed endpoints
    pmf = np.diff(out, prepend=0.0, append=1.0)
    # Interior buckets: pmf[1:-1] (there are n-1 buckets between out[0]..out[-1])
    interior = np.maximum(pmf[1:-1], min_step)
    for _ in range(8):
        over = interior > max_pmf
        if not np.any(over):
            break
        excess = float(np.sum(interior[over] - max_pmf))
        interior[over] = max_pmf
        under = interior < max_pmf
        if np.any(under) and excess > 0:
            headroom = max_pmf - interior[under]
            total_headroom = float(np.sum(headroom))
            if total_headroom > 0:
                interior[under] += excess * (headroom / total_headroom)
    target_mass = float(out[-1] - out[0])
    cur_mass = float(np.sum(interior))
    if cur_mass > 0:
        interior *= target_mass / cur_mass

    reconstructed = np.empty(n, dtype=float)
    reconstructed[0] = 0.0 if not open_lower_bound else max(0.001, float(out[0]))
    reconstructed[1:] = reconstructed[0] + np.cumsum(interior)
    if not open_upper_bound:
        reconstructed[-1] = 1.0
    else:
        reconstructed[-1] = min(0.999, float(reconstructed[-1]))

    # Final safety pass for floating-point monotonicity
    for i in range(1, n):
        if reconstructed[i] <= reconstructed[i - 1] + 5.1e-5:
            reconstructed[i] = min(1.0, reconstructed[i - 1] + 5.2e-5)
    if not open_upper_bound:
        reconstructed[-1] = 1.0
    if not open_lower_bound:
        reconstructed[0] = 0.0

    return [round(float(x), 8) for x in reconstructed]


def percentiles_to_cdf(
    quantile_estimates: Sequence[dict[float, float]],
    continuous_range: Sequence[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    inbound_outcome_count: int | None = None,
    use_log_space: bool = False,
    zero_point: float | None = None,
    df: float = 5.0,
) -> list[float]:
    """
    Convert an ensemble of percentile dicts (e.g. {10: v10, 25: v25, 50: v50, 75: v75, 90: v90})
    into a smooth Student-t mixture CDF evaluated at exact Metaculus `continuous_range` points.
    """
    x_grid = np.asarray(continuous_range, dtype=float)
    if len(x_grid) < 2:
        raise ValueError("continuous_range must contain at least 2 points")

    span = max(1e-9, float(x_grid[-1] - x_grid[0]))
    component_cdfs: list[np.ndarray] = []

    def to_working_space(vals: np.ndarray) -> np.ndarray:
        if use_log_space and zero_point is not None:
            shifted = np.maximum(vals - zero_point, 1e-9)
            return np.log(shifted)
        return vals

    x_work = to_working_space(x_grid)
    work_span = max(1e-9, float(x_work[-1] - x_work[0]))

    for est in quantile_estimates:
        pts = sorted((float(q), float(v)) for q, v in est.items() if math.isfinite(v))
        if not pts:
            continue
        p50 = dict(pts).get(50.0, float(np.median([v for _, v in pts])))
        p10 = dict(pts).get(10.0)
        p90 = dict(pts).get(90.0)
        p25 = dict(pts).get(25.0)
        p75 = dict(pts).get(75.0)

        med_w = float(to_working_space(np.array([p50]))[0])
        if p10 is not None and p90 is not None and p90 > p10:
            low_w, high_w = to_working_space(np.array([p10, p90]))
            scale_w = float(high_w - low_w) / (2.0 * float(student_t.ppf(0.90, df=df)))
        elif p25 is not None and p75 is not None and p75 > p25:
            low_w, high_w = to_working_space(np.array([p25, p75]))
            scale_w = float(high_w - low_w) / (2.0 * float(student_t.ppf(0.75, df=df)))
        else:
            scale_w = 0.18 * work_span

        # Floor dispersion so single-point overconfidence never wrecks log scores
        scale_w = max(scale_w, 0.035 * work_span)
        cdf_i = student_t.cdf((x_work - med_w) / scale_w, df=df)
        component_cdfs.append(cdf_i)

    if not component_cdfs:
        # Diffuse prior centered on grid midpoint
        mid_w = float(0.5 * (x_work[0] + x_work[-1]))
        raw = norm.cdf((x_work - mid_w) / max(1e-9, 0.25 * work_span))
    else:
        # Equal mixture of component CDFs + 8% diffuse uniform safety regularization
        mix = np.mean(np.vstack(component_cdfs), axis=0)
        uniform_cdf = (x_grid - x_grid[0]) / span
        raw = 0.92 * mix + 0.08 * uniform_cdf

    return standardize_cdf(
        raw.tolist(),
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        inbound_outcome_count=inbound_outcome_count,
    )


def score_binary_log(p: float, outcome: int) -> float:
    """Proper natural log score for binary outcome (0 or 1)."""
    pc = clip_prob(p, 1e-6, 1.0 - 1e-6)
    return math.log(pc) if outcome == 1 else math.log(1.0 - pc)


def score_brier(p: float, outcome: int) -> float:
    """Brier score (lower is better)."""
    return (p - float(outcome)) ** 2
