"""Statistics used by the analyses: Spearman correlation with a permutation test, and the question-level bootstrap.

No SciPy (not installed here): ranks, the Spearman coefficient and the normal quantiles are computed directly.

The bootstrap follows the paper's metric, the mean of the per-category accuracies. Each category's questions are
resampled with replacement (as many as it has); the macro mean is recomputed for every resample. Paired comparisons
use the same resampled questions for every arm. Each category draws from its own generator,
``numpy.random.default_rng([seed, category index])``, so a category's resamples do not depend on which other
categories or arms are analysed (common random numbers across comparisons) and results are reproducible.

The minimum detectable effect (MDE) of a comparison is ``(z_0.975 + z_0.80) * SE`` = 2.80 x the bootstrap standard
error of the difference: the smallest true difference that a two-sided 5% test would detect with 80% power.
"""

import math
from statistics import NormalDist

import numpy as np

N_BOOT = 10_000
MDE_FACTOR = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)  # 2.8016
TIE_DECIMALS = 9  # values equal after rounding to 1e-9 are ties (rankdata)


def rankdata(values) -> np.ndarray:
    """Return 1-based ranks, ties getting the average of the ranks they span (SciPy's ``rankdata`` default).

    Values are rounded to ``TIE_DECIMALS`` decimals first, so that two values that are equal in exact arithmetic but
    were summed in another order (e.g. two categories' gains of the same number of questions, 1e-15 apart) stay tied.
    Values closer than 1e-9 that really differ would tie too; accuracies and gains in % never are.
    """
    values = np.round(np.asarray(values, dtype=float), TIE_DECIMALS)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop + 1) / 2  # mean of ranks start+1 .. stop
        start = stop
    return ranks


def pearson(x, y) -> float:
    """Return the Pearson correlation of two equal-length sequences (NaN if either is constant)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    denominator = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / denominator if denominator > 0 else float("nan")


def spearman(x, y) -> float:
    """Return Spearman's rank correlation: the Pearson correlation of the (average-tie) ranks."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    return pearson(rankdata(x), rankdata(y))


def spearman_test(x, y, n_perm: int = 100_000, seed: int = 0) -> dict:
    """Return Spearman's rho with a two-sided permutation p-value (y permuted ``n_perm`` times, seeded).

    The p-value counts permutations whose |rho| is at least the observed |rho| (plus one, so it is never 0).
    """
    x_ranks, y_ranks = rankdata(x), rankdata(y)
    rho = pearson(x_ranks, y_ranks)
    if math.isnan(rho):
        return {"rho": rho, "p_perm": float("nan"), "n": len(x_ranks), "n_perm": 0}
    rng = np.random.default_rng(seed)
    xc = x_ranks - x_ranks.mean()
    yc = y_ranks - y_ranks.mean()
    scale = math.sqrt(float(xc @ xc) * float(yc @ yc))
    permuted = rng.permuted(np.tile(yc, (n_perm, 1)), axis=1)
    null = permuted @ xc / scale
    p = (1 + int(np.sum(np.abs(null) >= abs(rho) - 1e-12))) / (n_perm + 1)
    return {"rho": rho, "p_perm": p, "n": len(x_ranks), "n_perm": n_perm}


def resample_counts(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Return an ``[n_boot, n]`` int array: how often each of ``n`` items is drawn in each bootstrap resample.

    Each resample draws ``n`` items uniformly with replacement (``rng.integers``), so each row sums to ``n``.
    """
    draws = rng.integers(0, n, size=(n_boot, n))
    flat = (draws + n * np.arange(n_boot)[:, None]).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.int32)


def bootstrap_task_means(scores_by_task: dict[int, np.ndarray], n_boot: int = N_BOOT,
                         seed: int = 0) -> dict[int, np.ndarray]:
    """Return, per category, the bootstrap distribution of each arm's mean score.

    ``scores_by_task`` maps a category index to a ``[n_arms, n_questions]`` array of per-question scores (1/0 for a
    correct/wrong answer, or a fractional credit), the arms aligned on the same questions. Returns
    ``{category: [n_boot, n_arms]}`` means in % (x 100). Category c resamples with
    ``numpy.random.default_rng([seed, c])``.
    """
    out = {}
    for task, scores in scores_by_task.items():
        scores = np.atleast_2d(np.asarray(scores, dtype=float))
        n = scores.shape[1]
        counts = resample_counts(n, n_boot, np.random.default_rng([seed, int(task)]))
        out[task] = 100 * (counts @ scores.T) / n
    return out


def bootstrap_macro(scores_by_task: dict[int, np.ndarray], n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Return the bootstrap distribution ``[n_boot, n_arms]`` of each arm's macro mean (mean over categories, in %).

    Arms are paired: every arm uses the same resampled questions (see ``bootstrap_task_means``).
    """
    per_task = bootstrap_task_means(scores_by_task, n_boot=n_boot, seed=seed)
    return np.mean(np.stack([per_task[task] for task in sorted(per_task)]), axis=0)


def macro_of(scores_by_task: dict[int, np.ndarray]) -> np.ndarray:
    """Return each arm's observed macro mean (in %) from the same input as ``bootstrap_macro``."""
    means = [100 * np.atleast_2d(np.asarray(scores, dtype=float)).mean(axis=1)
             for _, scores in sorted(scores_by_task.items())]
    return np.mean(np.stack(means), axis=0)


def interval(observed: float, boot: np.ndarray, level: float = 0.95) -> dict:
    """Summarize a bootstrap distribution: estimate, standard error, percentile interval and MDE."""
    boot = np.asarray(boot, dtype=float)
    tail = 100 * (1 - level) / 2
    se = float(np.std(boot, ddof=1)) if len(boot) > 1 else float("nan")
    return {"estimate": float(observed), "se": se, "ci_low": float(np.percentile(boot, tail)),
            "ci_high": float(np.percentile(boot, 100 - tail)), "mde": MDE_FACTOR * se, "n_boot": len(boot)}
