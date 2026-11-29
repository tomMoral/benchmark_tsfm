"""In-context classification that shrinks its work until the GPU accepts it."""

import warnings
from abc import abstractmethod

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from benchmark_utils.adapters.base import BaseTSFMAdapter


def gpu_refused(error):
    """A CUDA out-of-memory or launch-grid error, raised by torch or by a model."""
    message = str(error)
    return isinstance(error, torch.OutOfMemoryError) or any(
        s in message for s in ("invalid configuration", "OOM", "out of memory")
    )


class InContextClassifier(BaseTSFMAdapter):
    """Classifier conditioned on the training windows at prediction time.

    The whole training set is the context, and the test windows go in chunks of
    ``chunk_size`` (all at once when None). A chunk the GPU refuses is halved.
    When the GPU refuses even a single test window, the context is halved,
    keeping the class proportions, and the prediction starts over.

    A subclass implements ``fit_context`` and ``predict_chunk``.
    """

    def __init__(self, X_train, y_train, chunk_size=None):
        self.X_train = list(X_train)
        self.y_train = np.asarray(y_train)
        self.chunk_size = chunk_size

    @abstractmethod
    def fit_context(self, X, y):
        """Condition the model on the context windows ``X`` and labels ``y``."""

    @abstractmethod
    def predict_chunk(self, x):
        """Return the labels of the test windows ``x``."""

    def predict(self, x):
        size, preds = len(self.y_train), None
        while preds is None:
            keep = np.arange(size)
            if size < len(self.y_train):
                keep, _ = train_test_split(
                    np.arange(len(self.y_train)),
                    train_size=size,
                    stratify=self.y_train,
                    random_state=0,
                )
            try:
                self.fit_context([self.X_train[i] for i in keep], self.y_train[keep])
                preds = self._predict_chunks(x)
            except Exception as e:  # some models wrap the CUDA OOM error
                if not gpu_refused(e):
                    raise
                torch.cuda.empty_cache()
                size //= 2
                warnings.warn(f"{type(self).__name__} context reduced to {size}")
        return preds

    def _predict_chunks(self, x):
        step = self.chunk_size or len(x)
        chunks = [(i, min(i + step, len(x))) for i in range(0, len(x), step)]
        preds = {}
        while chunks:
            start, stop = chunks.pop()
            try:
                preds[start] = np.asarray(self.predict_chunk(x[start:stop]))
            except Exception as e:
                if not gpu_refused(e) or stop - start == 1:
                    raise
                torch.cuda.empty_cache()
                mid = (start + stop) // 2
                chunks += [(start, mid), (mid, stop)]
        return np.concatenate([preds[k] for k in sorted(preds)])
