"""In-context classification with a forecaster that reads covariates.

Each test series becomes one forecasting task whose covariates hold the
labelled training series (the supports): their class is given as a known
future covariate, and the forecast of the query's horizon is decoded into a
class. The forecaster must read each task on its own (no cross-learning
between tasks), else the queries of a batch see each other.
"""

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from benchmark_utils.covariates import Covariates

from .base import BaseTSFMAdapter


def _zscore(x):
    """Each channel of a (T, C) series to zero mean and unit variance."""
    std = np.nanstd(x, axis=0)
    return (x - np.nanmean(x, axis=0)) / np.where(std > 0, std, 1.0)


def _row(x):
    """The (T, 1) unit-variance mean of the z-scored channels of a (T, C) series."""
    return _zscore(_zscore(x).mean(axis=1, keepdims=True))


class ClassifierICLAdapter(BaseTSFMAdapter):
    """Classify by forecasting the label, with labelled series as covariates.

    Parameters
    ----------
    solver : BaseTSFMSolver
        A solver with ``forecast_batch`` that reads past and future covariates.
    encoding : {"series", "label_row"}
        "series": the target is the query, z-scored; each support is one
        covariate, its z-scored series then its class level over the horizon,
        so a label sits in the same row as its series. "label_row": the
        target is a label row, -1 over the context; the covariates are every
        series and, per support, a label row, -1 then its class index.
    n_support : int
        Training series kept as supports, taken from each class in turn.
    horizon : int
        Steps forecast, whose median is averaged into one value.
    queries_per_call : int
        Tasks per ``forecast_batch`` call.
    """

    def __init__(
        self, solver, encoding="series", n_support=256, horizon=16, queries_per_call=16
    ):
        self.solver = solver
        self.encoding = encoding
        self.n_support = n_support
        self.horizon = horizon
        self.queries_per_call = queries_per_call
        self._label_enc = LabelEncoder()

    def fit(self, X_train, y_train, **kwargs):
        y = self._label_enc.fit_transform(y_train)
        # Round-robin over the shuffled classes keeps every class, even a singleton.
        rng = np.random.default_rng(0)
        rank = np.empty(len(y))
        for k in np.unique(y):
            members = np.flatnonzero(y == k)
            rank[rng.permutation(members)] = np.arange(len(members))
        idx = np.sort(np.argsort(rank, kind="stable")[: self.n_support])
        self._X = [
            np.asarray(X_train[i], dtype=np.float32).reshape(len(X_train[i]), -1)
            for i in idx
        ]
        self._y = y[idx]
        n_classes = len(self._label_enc.classes_)
        # Symmetric around 0, so the forecaster's sign-flip averaging keeps them.
        self._levels = 2.0 * np.arange(n_classes) - (n_classes - 1)
        return self

    def _task(self, x):
        """The (target, Covariates) of the query ``x`` (T, C)."""
        T, H = len(x), self.horizon
        # Supports are cut or left-padded with NaN to the query's length.
        supports = np.full((len(self._X), T, x.shape[1]), np.nan, dtype=np.float32)
        for i, s in enumerate(self._X):
            n = min(T, len(s))
            supports[i, T - n :] = s[len(s) - n :]
        if self.encoding == "series":
            target = _row(x)
            past = np.concatenate([_row(s) for s in supports], axis=1)  # (T, N)
            future = np.repeat(self._levels[self._y][None], H, axis=0)
            return target, Covariates(future_covars=[np.concatenate([past, future])])
        target = np.full((T, 1), -1.0, dtype=np.float32)
        series = (
            np.concatenate([x[None], supports]).transpose(1, 0, 2).reshape(T, -1)
        )  # (T, (N + 1) * C)
        labels = np.concatenate(
            [
                np.full((T, len(self._y)), -1.0),
                np.repeat(self._y[None].astype(float), H, axis=0),
            ]
        )
        return target, Covariates(hist_covars=[series], future_covars=[labels])

    def predict(self, X):
        median = list(self.solver.quantile_levels).index(0.5)
        values = []
        for start in range(0, len(X), self.queries_per_call):
            tasks = [
                self._task(np.asarray(x, dtype=np.float32).reshape(len(x), -1))
                for x in X[start : start + self.queries_per_call]
            ]
            inputs = [torch.as_tensor(t, dtype=torch.float32) for t, _ in tasks]
            preds = self.solver.forecast_batch(
                inputs, [c for _, c in tasks], self.horizon
            )
            values.extend(
                float(np.asarray(p)[..., median].mean()) for p in preds
            )  # p: (H, C, Q)
        levels = (
            self._levels if self.encoding == "series" else np.arange(len(self._levels))
        )
        classes = np.abs(np.asarray(values)[:, None] - levels[None]).argmin(axis=1)
        return self._label_enc.inverse_transform(classes)
