"""Product 03 evaluation kernels (Compute context), from the approved G-204 kit, sections 4 and 5.

Metrics: AUROC (Mann-Whitney, average ranks for ties), Brier, Brier skill against the fire's own
base rate, ECE with a 10-bin reliability table, calibration-in-the-large and intercept-only
recalibration (one-parameter MLE offset by bisection, rank-preserving).

Resampling: res-7 block split, block bootstrap, paired block bootstrap, grouped permutation importance
and a block-stratified Mantel-Haenszel risk difference (the confounding guard for the 02 <-> 03
flywheel). All randomness comes from ``StableRng``: uniforms built from PCG64's raw 64-bit stream,
which NumPy keeps fixed across releases, so a seed gives the same split and the same CIs on any
NumPy 2.x (Generator's distribution methods carry no such promise).

Model: ridge logistic by IRLS with a standardiser, frozen and hashed (``model_hash``) before the
out-of-fire test set is opened. NumPy only, no I/O.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

METHOD_VER = "0.1.0"
SEED = 20261127
REPS = 500
IMPORTANCE_REPS = 200
BINS = 10

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
Metric = Callable[[npt.ArrayLike, npt.ArrayLike], float]


class StableRng:
    """Version-stable randomness: 53-bit uniforms from PCG64's raw stream."""

    def __init__(self, seed: int) -> None:
        self._bg = np.random.PCG64(seed)

    def random(self, n: int) -> F64:
        raw = self._bg.random_raw(n)
        out: F64 = (np.asarray(raw, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) * (2.0**-53)
        return out

    def integers(self, high: int, n: int) -> I64:
        out: I64 = np.minimum((self.random(n) * high).astype(np.int64), high - 1)
        return out

    def permutation(self, n: int) -> I64:
        out: I64 = np.argsort(self.random(n), kind="stable").astype(np.int64)
        return out

    def normal(self, shape: int | tuple[int, ...]) -> F64:
        size = int(np.prod(shape))
        u1 = self.random(size)
        u2 = self.random(size)
        z: F64 = np.sqrt(-2.0 * np.log1p(-u1)) * np.cos(2.0 * np.pi * u2)
        return z.reshape(shape)


# --------------------------------------------------------------------------- metrics


def _avg_ranks(x: F64) -> F64:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    out: F64 = (sums / cnt)[inv]
    return out


def auroc(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    ya = np.asarray(y)
    pa = np.asarray(p, dtype=np.float64)
    n1 = int(ya.sum())
    n0 = len(ya) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("AUROC needs both classes")
    r = _avg_ranks(pa)
    return float((r[ya == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    return float(np.mean((pa - ya) ** 2))


def brier_skill(y: npt.ArrayLike, p: npt.ArrayLike, base_rate: float | None = None) -> float:
    """BSS against the fire's own base rate: climatology scores 0, a perfect forecast 1."""
    ya = np.asarray(y, dtype=np.float64)
    b = float(ya.mean()) if base_rate is None else base_rate
    return 1.0 - brier(ya, p) / brier(ya, np.full(len(ya), b))


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    n: int
    mean_p: float
    observed: float


def reliability_table(y: npt.ArrayLike, p: npt.ArrayLike, bins: int = BINS) -> list[ReliabilityBin]:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    idx = np.minimum((pa * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append(
                ReliabilityBin(
                    b / bins, (b + 1) / bins, int(m.sum()), float(pa[m].mean()), float(ya[m].mean())
                )
            )
    return rows


def ece(y: npt.ArrayLike, p: npt.ArrayLike, bins: int = BINS) -> float:
    n = len(np.asarray(y))
    return float(sum(r.n / n * abs(r.mean_p - r.observed) for r in reliability_table(y, p, bins)))


def calibration_in_the_large(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    """mean(p) - mean(y). Positive means the model over-predicts destruction."""
    return float(np.mean(np.asarray(p, dtype=np.float64)) - np.mean(np.asarray(y, dtype=np.float64)))


def _logit(p: npt.ArrayLike) -> F64:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    out: F64 = np.log(q / (1 - q))
    return out


def sigmoid(z: npt.ArrayLike) -> F64:
    out: F64 = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
    return out


def intercept_offset(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    """MLE offset a with sum(y - sigmoid(logit(p) + a)) = 0, by bisection."""
    z = _logit(p)
    target = float(np.mean(np.asarray(y, dtype=np.float64)))
    lo, hi = -20.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if float(sigmoid(z + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def apply_offset(p: npt.ArrayLike, a: float) -> F64:
    return sigmoid(_logit(p) + a)


# --------------------------------------------------------------------------- resampling


def block_split(
    blocks: Sequence[str],
    y: npt.ArrayLike,
    train_frac: float = 0.70,
    frac_tol: float = 0.02,
    share_tol: float = 0.03,
    seed: int = SEED,
    max_tries: int = 5000,
) -> npt.NDArray[np.bool_]:
    """Whole res-7 blocks to train (True) / validation (False): structure share train_frac +- frac_tol,
    destroyed shares within share_tol. Seeded, so the split is reproducible."""
    b = np.asarray(blocks)
    ya = np.asarray(y, dtype=np.float64)
    keys, inv = np.unique(b, return_inverse=True)
    sizes = np.bincount(inv)
    pos = np.bincount(inv, weights=ya)
    n, npos = len(ya), float(ya.sum())
    rng = StableRng(seed)
    for _ in range(max_tries):
        perm = rng.permutation(len(keys))
        cum = np.cumsum(sizes[perm])
        k = int(np.searchsorted(cum, train_frac * n)) + 1
        tr = perm[:k]
        ntr = int(sizes[tr].sum())
        if abs(ntr / n - train_frac) > frac_tol or ntr == n:
            continue
        ptr = float(pos[tr].sum())
        if abs(ptr / ntr - (npos - ptr) / (n - ntr)) <= share_tol:
            mask = np.zeros(len(keys), dtype=bool)
            mask[tr] = True
            out: npt.NDArray[np.bool_] = mask[inv]
            return out
    raise RuntimeError("no block split met the balance constraints")


def _block_index(blocks: Sequence[str]) -> list[I64]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[str(b)].append(i)
    return [np.asarray(by[k], dtype=np.int64) for k in sorted(by)]


def _draws(blocks: Sequence[str], reps: int, seed: int) -> Iterator[I64]:
    """Row indices of ``reps`` res-7 block resamples, generated lazily (one array at a time)."""
    idx = _block_index(blocks)
    rng = StableRng(seed)
    for _ in range(reps):
        yield np.concatenate([idx[j] for j in rng.integers(len(idx), len(idx))])


@dataclass(frozen=True)
class Interval:
    point: float
    lo: float
    hi: float
    n_valid: int

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def _interval(point: float, stats: list[float], alpha: float) -> Interval:
    if not stats:
        return Interval(point, float("nan"), float("nan"), 0)
    s = np.sort(np.asarray(stats))
    return Interval(point, float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2)), len(s))


def block_bootstrap(
    y: npt.ArrayLike,
    p: npt.ArrayLike,
    blocks: Sequence[str],
    metric: Metric = auroc,
    reps: int = REPS,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Interval:
    """Resample whole res-7 blocks with replacement; reps where one class vanishes are skipped."""
    ya = np.asarray(y)
    pa = np.asarray(p, dtype=np.float64)
    stats = []
    for ii in _draws(blocks, reps, seed):
        yy = ya[ii]
        if 0 < yy.sum() < len(yy):
            stats.append(metric(yy, pa[ii]))
    return _interval(metric(ya, pa), stats, alpha)


def paired_block_bootstrap_diff(
    y: npt.ArrayLike,
    p_a: npt.ArrayLike,
    p_b: npt.ArrayLike,
    blocks: Sequence[str],
    metric: Metric = auroc,
    reps: int = REPS,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Interval:
    """metric(p_a) - metric(p_b) on the same resampled blocks. 'A beats B' only if lo > 0."""
    ya = np.asarray(y)
    a = np.asarray(p_a, dtype=np.float64)
    b = np.asarray(p_b, dtype=np.float64)
    d = []
    for ii in _draws(blocks, reps, seed):
        yy = ya[ii]
        if 0 < yy.sum() < len(yy):
            d.append(metric(yy, a[ii]) - metric(yy, b[ii]))
    return _interval(metric(ya, a) - metric(ya, b), d, alpha)


def mh_risk_difference(y: npt.ArrayLike, exposed: npt.ArrayLike, strata: npt.ArrayLike) -> float:
    """Mantel-Haenszel risk difference P(y=1 | exposed) - P(y=1 | not), pooled over strata with
    weights n1*n0/n. Strata holding only one exposure level carry no weight. NaN if none can.
    ``strata`` is a label per row (strings, or integer codes for speed inside a bootstrap)."""
    ya = np.asarray(y, dtype=np.float64)
    ea = np.asarray(exposed, dtype=bool).astype(np.float64)
    _, code = np.unique(np.asarray(strata), return_inverse=True)
    n1 = np.bincount(code, weights=ea)
    n0 = np.bincount(code, weights=1.0 - ea)
    s1 = np.bincount(code, weights=ya * ea)
    s0 = np.bincount(code, weights=ya * (1.0 - ea))
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return float("nan")
    w = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
    rd = s1[ok] / n1[ok] - s0[ok] / n0[ok]
    return float((w * rd).sum() / w.sum())


def informative_strata(exposed: npt.ArrayLike, strata: npt.ArrayLike) -> int:
    """Strata holding both exposure levels: the only ones that inform the MH estimate."""
    ea = np.asarray(exposed, dtype=bool).astype(np.float64)
    _, code = np.unique(np.asarray(strata), return_inverse=True)
    n1 = np.bincount(code, weights=ea)
    n0 = np.bincount(code, weights=1.0 - ea)
    return int(((n1 > 0) & (n0 > 0)).sum())


def crude_risk_difference(y: npt.ArrayLike, exposed: npt.ArrayLike) -> float:
    ya = np.asarray(y, dtype=np.float64)
    ea = np.asarray(exposed, dtype=bool)
    if ea.all() or not ea.any():
        return float("nan")
    return float(ya[ea].mean()) - float(ya[~ea].mean())


def bootstrap_statistic(
    stat: Callable[[I64], float],
    blocks: Sequence[str],
    reps: int = REPS,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Interval:
    """Generic block bootstrap: ``stat`` maps row indices to a number (NaN reps are skipped)."""
    point = stat(np.arange(len(blocks), dtype=np.int64))
    vals = [v for v in (stat(ii) for ii in _draws(blocks, reps, seed)) if not np.isnan(v)]
    return _interval(point, vals, alpha)


# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Standardizer:
    mu: F64
    sd: F64

    @classmethod
    def fit(cls, x: F64) -> Standardizer:
        sd = x.std(axis=0)
        sd[sd == 0] = 1.0
        return cls(x.mean(axis=0), sd)

    def transform(self, x: F64) -> F64:
        out: F64 = (x - self.mu) / self.sd
        return out


def fit_logistic(x: F64, y: npt.ArrayLike, l2: float = 1.0, iters: int = 50, tol: float = 1e-10) -> F64:
    """Ridge logistic regression by Newton/IRLS; the intercept is not penalised. Weights [b0, b...]."""
    ya = np.asarray(y, dtype=np.float64)
    n, k = x.shape
    xb = np.hstack([np.ones((n, 1)), x])
    w = np.zeros(k + 1)
    pen = np.full(k + 1, l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = sigmoid(xb @ w)
        g = xb.T @ (p - ya) + pen * w
        h = (xb * (p * (1 - p))[:, None]).T @ xb + np.diag(pen)
        step = np.linalg.solve(h, g)
        w -= step
        if float(np.max(np.abs(step))) < tol:
            break
    return w


def predict_logistic(w: F64, x: F64) -> F64:
    return sigmoid(w[0] + x @ w[1:])


def _canon(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return [round(float(v), 8) for v in o.ravel()]
    if isinstance(o, Mapping):
        return {str(k): _canon(v) for k, v in sorted(o.items())}
    if isinstance(o, list | tuple):
        return [_canon(v) for v in o]
    if isinstance(o, float | np.floating):
        return round(float(o), 8)
    if isinstance(o, np.integer):
        return int(o)
    return o


def model_hash(obj: Mapping[str, Any]) -> str:
    """sha256 of canonical JSON of the frozen model (floats rounded to 1e-8, keys sorted).
    Recorded and committed before the out-of-fire set is scored; the scorer re-hashes."""
    blob = json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def grouped_permutation_importance(
    predict: Callable[[F64], F64],
    x: F64,
    y: npt.ArrayLike,
    groups: Mapping[str, Sequence[int]],
    blocks: Sequence[str],
    reps: int = IMPORTANCE_REPS,
    seed: int = SEED,
    metric: Metric = auroc,
) -> tuple[float, dict[str, Interval]]:
    """Metric drop when a named column group (e.g. all 64 embedding dims as ONE group) is permuted
    jointly. CI from res-7 block draws, re-permuting inside each draw."""
    ya = np.asarray(y)
    base = metric(ya, predict(x))
    rng = StableRng(seed)
    draws = list(_draws(blocks, reps, seed + 1))
    out: dict[str, Interval] = {}
    for name, cols_seq in groups.items():
        cols = list(cols_seq)
        xp = x.copy()
        xp[:, cols] = x[rng.permutation(len(x))][:, cols]
        point = base - metric(ya, predict(xp))
        drops = []
        for ii in draws:
            yy = ya[ii]
            if not 0 < yy.sum() < len(yy):
                continue
            xi = x[ii]
            xq = xi.copy()
            xq[:, cols] = xi[rng.permutation(len(xi))][:, cols]
            drops.append(metric(yy, predict(xi)) - metric(yy, predict(xq)))
        out[name] = _interval(float(point), drops, 0.05)
    return base, out
