"""Statistics used by every experiment: Wilson / bootstrap intervals, paired tests, Holm correction, agreement, correlation."""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import stats as sps


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """(low, high, point) Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0, float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half), p)


def bootstrap_ci(x: Sequence[float], stat: Callable = np.mean, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    a = np.asarray(list(x), dtype=float)
    if a.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = np.apply_along_axis(stat, 1, a[idx])
    return (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)), float(stat(a)))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value. b = pairs where A is positive and B negative; c = the reverse."""
    n = b + c
    if n == 0:
        return 1.0
    return float(sps.binomtest(min(b, c), n, 0.5).pvalue)


def paired_binary(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    assert len(a) == len(b)
    bb = sum(1 for x, y in zip(a, b) if x and not y)
    cc = sum(1 for x, y in zip(a, b) if y and not x)
    return {"a_only": bb, "b_only": cc, "p": mcnemar_exact(bb, cc), "odds_ratio": (bb / cc) if cc else float("inf") if bb else 1.0}


def wilcoxon_paired(x: Sequence[float], y: Sequence[float]) -> float:
    d = np.asarray(list(x), float) - np.asarray(list(y), float)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox").pvalue)


def hodges_lehmann(x: Sequence[float], y: Sequence[float]) -> float:
    d = np.asarray(list(x), float) - np.asarray(list(y), float)
    walsh = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    return float(np.median(walsh)) if walsh else float("nan")


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: List[List]) -> float:
    """ratings[i] = list of labels given to item i by each rater (same number of raters per item)."""
    cats = sorted({r for row in ratings for r in row})
    n_raters = len(ratings[0])
    counts = np.array([[row.count(c) for c in cats] for row in ratings], float)
    p_i = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe)) if pe != 1 else 1.0


def spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    r = sps.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def median_iqr(x: Iterable[float]) -> Tuple[float, float, float]:
    a = np.asarray(list(x), float)
    return (float(np.median(a)), float(np.quantile(a, 0.25)), float(np.quantile(a, 0.75))) if a.size else (float("nan"),) * 3
