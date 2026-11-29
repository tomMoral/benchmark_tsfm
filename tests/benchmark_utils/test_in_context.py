import numpy as np
import pytest

from benchmark_utils.in_context import InContextClassifier


class _Fake(InContextClassifier):
    """Refuses a context above ``max_context`` or a chunk above ``max_chunk``."""

    def __init__(self, X, y, max_context, max_chunk, chunk_size=None):
        super().__init__(X, y, chunk_size)
        self.max_context, self.max_chunk = max_context, max_chunk
        self.contexts, self.chunks = [], []

    def fit_context(self, X, y):
        self.contexts.append(len(y))

    def predict_chunk(self, x):
        if self.contexts[-1] > self.max_context or len(x) > self.max_chunk:
            raise RuntimeError("CUDA out of memory")
        self.chunks.append(len(x))
        return np.asarray(x)[:, 0]


def test_halves_test_chunks_then_context():
    X, y = [np.array([i]) for i in range(64)], np.arange(64) % 2
    x = np.arange(10)[:, None]
    model = _Fake(X, y, max_context=20, max_chunk=3, chunk_size=8)
    with pytest.warns(UserWarning, match="context reduced"):
        preds = model.predict(x)
    np.testing.assert_array_equal(preds, np.arange(10))
    assert model.contexts == [64, 32, 16]
    assert max(model.chunks) <= 3 and sum(model.chunks) == 10


def test_other_errors_propagate():
    class _Broken(_Fake):
        def predict_chunk(self, x):
            raise ValueError("bad input")

    model = _Broken([np.zeros(1)] * 4, np.arange(4) % 2, max_context=4, max_chunk=4)
    with pytest.raises(ValueError, match="bad input"):
        model.predict(np.zeros((2, 1)))
