"""Helpers shared by the EEG datasets and solvers.

EEG datasets return windows in µV, filtered but not standardized, with the
electrode names (``ch_names``) and the sampling frequency (``sfreq``). Each
solver normalizes the windows as its model was pretrained.
"""

from math import gcd

import numpy as np
from scipy.signal import resample_poly


def resample(x: np.ndarray, sfreq: float, target_sfreq: float) -> np.ndarray:
    """Resample windows along their last axis with a polyphase filter.

    Parameters
    ----------
    x : np.ndarray (..., T)
        Windows, time last.
    sfreq, target_sfreq : float
        Sampling frequencies of ``x`` and of the output, in Hz.

    Returns
    -------
    np.ndarray (..., T')
        ``x`` itself when the frequencies match, else the anti-aliased
        resampled windows.
    """
    if sfreq == target_sfreq:
        return x
    g = gcd(int(sfreq), int(target_sfreq))
    return resample_poly(x, up=int(target_sfreq) // g, down=int(sfreq) // g, axis=-1)


def euclidean_align(X: list, groups: np.ndarray) -> list:
    """Euclidean alignment (He and Wu, 2019) of the windows of each group.

    The windows of a group, one subject-session, are whitened by the inverse
    square root of their mean spatial covariance, then rescaled to keep the
    group's mean channel variance, so that they stay in µV. The covariance is
    computed on all the windows of the group, test windows included, without
    their labels.

    Parameters
    ----------
    X : list of np.ndarray (T, C)
        The windows.
    groups : np.ndarray (N,)
        The group of each window.

    Returns
    -------
    list of np.ndarray (T, C)
        The aligned windows, in the order of ``X``.
    """
    X_aligned = list(X)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        windows = np.stack([X[i] for i in idx]).astype(np.float64)  # (n, T, C)
        n_channels = windows.shape[2]
        samples = windows.reshape(-1, n_channels)
        cov = samples.T @ samples / len(samples)  # (C, C)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-12 * eigvals.max())
        inv_sqrt = eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.T
        # The square root of the mean channel variance, in µV.
        scale = np.sqrt(np.trace(cov) / n_channels)
        aligned = windows @ (inv_sqrt * scale)
        for i, x in zip(idx, aligned):
            X_aligned[i] = x.astype(np.float32)
    return X_aligned


def split_subjects(
    X_per_subject: list, y_per_subject: list, train_ratio: float, seed: int
) -> dict:
    """Draw the training subjects at random and pool the windows.

    Parameters
    ----------
    X_per_subject : list of list of np.ndarray (T, C)
        The windows of each subject.
    y_per_subject : list of list of int
        Their labels.
    train_ratio : float
        Fraction of the subjects in the training set.
    seed : int

    Returns
    -------
    dict
        ``X_train``, ``y_train``, ``X_test`` and ``y_test``.
    """
    n_subjects = len(X_per_subject)
    rng = np.random.RandomState(seed)
    n_train = int(n_subjects * train_ratio)
    train = sorted(rng.choice(n_subjects, size=n_train, replace=False))
    test = [i for i in range(n_subjects) if i not in train]
    return dict(
        X_train=[x for i in train for x in X_per_subject[i]],
        y_train=np.array([y for i in train for y in y_per_subject[i]], dtype=np.int64),
        X_test=[x for i in test for x in X_per_subject[i]],
        y_test=np.array([y for i in test for y in y_per_subject[i]], dtype=np.int64),
    )
