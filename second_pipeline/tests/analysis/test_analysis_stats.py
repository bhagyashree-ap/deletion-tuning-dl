"""Tests for analysis.stats: ranks, Spearman, permutation test, the within-category bootstrap."""

import numpy as np
import pytest

from analysis import stats


def test_rankdata_averages_ties():
    assert stats.rankdata([10, 20, 20, 30]).tolist() == [1, 2.5, 2.5, 4]
    assert stats.rankdata([3, 1, 2]).tolist() == [3, 1, 2]
    assert stats.rankdata([5, 5, 5]).tolist() == [2, 2, 2]


def test_rankdata_keeps_ties_that_summation_order_breaks():
    # Two gains that are equal in exact arithmetic but summed in another order differ in the last bit.
    a = 0.1 + 0.2 - 0.3  # 0 in exact arithmetic
    c, d = (0.1 + 0.2) + 0.3, 0.1 + (0.2 + 0.3)
    assert a != 0.0 and c != d  # the floats really differ
    assert stats.rankdata([c, 0.0, d, a]).tolist() == [3.5, 1.5, 3.5, 1.5]
    assert stats.spearman([c, d, 1.0], [1, 2, 3]) == pytest.approx(stats.spearman([0.6, 0.6, 1.0], [1, 2, 3]))
    # values 1e-6 apart are not ties
    assert stats.rankdata([1.0, 1.0 + 1e-6]).tolist() == [1, 2]


def test_spearman_known_values():
    assert stats.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)  # 1 - 6 * 4 / (5 * 24)
    assert stats.spearman([1, 2, 3, 4], [1, 8, 27, 64]) == pytest.approx(1.0)  # monotone, not linear
    assert stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # with ties: the Pearson correlation of the average ranks
    x, y = [1, 2, 2, 3], [1, 3, 2, 4]
    assert stats.spearman(x, y) == pytest.approx(np.corrcoef([1, 2.5, 2.5, 4], [1, 3, 2, 4])[0, 1])
    assert np.isnan(stats.spearman([1, 1, 1], [1, 2, 3]))


def test_spearman_permutation_test():
    x = np.arange(14)
    perfect = stats.spearman_test(x, x * 2 + 1, n_perm=20_000, seed=0)
    assert perfect["rho"] == pytest.approx(1.0)
    assert perfect["p_perm"] < 0.001
    y = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]
    a = stats.spearman_test(x, y, n_perm=5_000, seed=3)
    assert a == stats.spearman_test(x, y, n_perm=5_000, seed=3)  # seeded
    assert a["rho"] == pytest.approx(stats.spearman(x, y))
    assert 0 < a["p_perm"] <= 1
    # the permutation p-value of a weak correlation is far from 0, and close to its normal approximation
    z = a["rho"] * np.sqrt(len(x) - 1)
    from statistics import NormalDist
    assert a["p_perm"] == pytest.approx(2 * (1 - NormalDist().cdf(abs(z))), abs=0.08)


def test_resample_counts_rows_sum_to_n_and_are_seeded():
    counts = stats.resample_counts(7, 1000, np.random.default_rng(0))
    assert counts.shape == (1000, 7)
    assert (counts.sum(axis=1) == 7).all()
    assert np.array_equal(counts, stats.resample_counts(7, 1000, np.random.default_rng(0)))
    assert abs(counts.mean() - 1.0) < 1e-12  # each item drawn once per resample on average


def test_bootstrap_is_paired_deterministic_and_per_task():
    rng = np.random.default_rng(0)
    a = {t: (rng.random(50 + t) < 0.3).astype(float) for t in range(3)}
    b = {t: (rng.random(50 + t) < 0.5).astype(float) for t in range(3)}
    both = {t: np.stack([a[t], b[t]]) for t in a}
    boot = stats.bootstrap_macro(both, n_boot=2000, seed=7)
    assert boot.shape == (2000, 2)
    assert np.array_equal(boot, stats.bootstrap_macro(both, n_boot=2000, seed=7))
    assert not np.array_equal(boot, stats.bootstrap_macro(both, n_boot=2000, seed=8))
    same = stats.bootstrap_macro({t: np.stack([a[t], a[t]]) for t in a}, n_boot=500, seed=0)
    assert np.array_equal(same[:, 0], same[:, 1])  # identical arms: identical resamples
    observed = stats.macro_of(both)
    assert observed[0] == pytest.approx(np.mean([100 * a[t].mean() for t in a]))
    # a category's draws do not depend on the other categories
    alone = stats.bootstrap_task_means({2: a[2]}, n_boot=300, seed=7)[2]
    together = stats.bootstrap_task_means({0: a[0], 2: a[2]}, n_boot=300, seed=7)[2]
    assert np.array_equal(alone, together)


def test_interval_and_mde():
    boot = np.random.default_rng(0).normal(1.0, 2.0, 100_000)
    out = stats.interval(1.0, boot)
    assert out["se"] == pytest.approx(2.0, rel=0.01)
    assert out["ci_low"] == pytest.approx(1.0 - 1.96 * 2.0, abs=0.05)
    assert out["ci_high"] == pytest.approx(1.0 + 1.96 * 2.0, abs=0.05)
    assert out["mde"] == pytest.approx(2.8016 * out["se"], rel=1e-4)
