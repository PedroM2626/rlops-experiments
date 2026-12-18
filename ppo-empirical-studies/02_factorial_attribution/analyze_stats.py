"""Paired inference on independent seed pairs."""

import numpy as np


def sign_flip_p(diffs):
    """Two-sided absolute mean test under exchangeable within-pair labels."""
    x = np.asarray(diffs, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite paired seed differences")
    x = x[x != 0]
    if not x.size:
        return 1.0
    # Include ties, allowing for summation roundoff.
    threshold = abs(x.sum()) - 8 * np.finfo(float).eps * len(x) * np.abs(x).sum()
    if len(x) <= 18:
        sums = np.zeros(1)
        for value in x:
            sums = np.concatenate((sums + value, sums - value))
        return float(np.mean(np.abs(sums) >= threshold))
    rng = np.random.default_rng(12345)
    hits = 0
    for _ in range(100):
        signs = rng.choice([-1, 1], size=(1000, len(x)))
        hits += np.count_nonzero(np.abs((signs * x).sum(axis=1)) >= threshold)
    return (hits + 1) / 100001


def holm(ps):
    order = np.argsort(ps)
    out = np.empty(len(ps))
    out[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(ps)[order] * np.arange(len(ps), 0, -1)))
    return out


def bootstrap_paired_ci(diffs, n_boot, rng):
    p = sign_flip_p(diffs)
    boots = rng.choice(diffs, size=(n_boot, len(diffs)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi), p


def cliff_delta(a, b):
    import numpy as _np
    a, b = _np.asarray(a, float), _np.asarray(b, float)
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / max(len(a) * len(b), 1)
