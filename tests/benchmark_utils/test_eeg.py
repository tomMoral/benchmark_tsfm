"""Tests for the Euclidean alignment of EEG windows."""

import numpy as np

from benchmark_utils.eeg import euclidean_align


def _group_cov(windows):
    samples = np.concatenate(windows).astype(np.float64)
    return samples.T @ samples / len(samples)


def test_euclidean_align_whitens_each_group():
    rng = np.random.default_rng(0)
    # Two groups of correlated channels, with a different mixing and power each.
    mixings = [rng.normal(size=(3, 3)), 10 * rng.normal(size=(3, 3))]
    groups = np.array([0, 1, 0, 1, 0, 1])
    X = [(rng.normal(size=(200, 3)) @ mixings[g]).astype(np.float32) for g in groups]

    X_aligned = euclidean_align(X, groups)

    assert len(X_aligned) == len(X)
    for group in (0, 1):
        before = _group_cov([X[i] for i in np.flatnonzero(groups == group)])
        after = _group_cov([X_aligned[i] for i in np.flatnonzero(groups == group)])
        mean_variance = np.trace(before) / 3
        # Proportional to the identity, with the same mean channel variance.
        np.testing.assert_allclose(after / mean_variance, np.eye(3), atol=1e-5)
    assert all(x.shape == (200, 3) and x.dtype == np.float32 for x in X_aligned)
