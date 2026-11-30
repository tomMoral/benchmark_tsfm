"""TimesFM-3 solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``TimesFM3Evaluator.predict_batch``

As fev-bench's TimesFM-3 entry, the targets of a window are forecast
jointly with variate attention, ``hist_covars`` go as past-only covariates
and ``future_covars`` as past-future covariates (category codes as values),
with symmetric averaging and non-negative clipping.

References
----------
    https://github.com/google-research/timesfm
"""

import math
from collections.abc import Sequence

import numpy as np
import torch
from timesfm3 import ModelConfig, TimesFM3Evaluator

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.covariates import Covariates
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    """Google TimesFM-3 zero-shot solver."""

    name = "TimesFM3"

    requirements = ["pip::timesfm[torch]>=3"]

    sampling_strategy = "run_once"

    # Longest history fed to the model, as fev-bench.
    MAX_CONTEXT = 15360

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self) -> str:
        return "google/timesfm-3.0-pytorch"

    def load_model(self, device, dtype):
        config = ModelConfig(
            checkpoint_path=self.model_id,
            per_core_batch_size=64,
            use_variate_attention=True,
            use_sdpa=True,
            device=str(device),
        )
        return TimesFM3Evaluator(config)

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(
        self,
        inputs: list[torch.Tensor],
        covariates: Sequence[Covariates],
        prediction_length: int,
    ) -> list[torch.Tensor]:
        contexts, past, known = [], [], []
        for inp, cov in zip(inputs, covariates):
            contexts.append(inp.numpy().T[:, -self.MAX_CONTEXT :])  # (V, T)
            n_ctx = contexts[-1].shape[1]
            past.append(
                None
                if cov.hist_covars is None
                else np.asarray(cov.hist_covars[0], np.float32).T[:, -n_ctx:]
            )
            known.append(
                None
                if cov.future_covars is None
                else np.asarray(cov.future_covars[0], np.float32).T[
                    :, -(n_ctx + prediction_length) :
                ]
            )

        # fev-bench's batch size: 64 full-length single-variate contexts.
        n_rows = sum(len(a) for a in (contexts[0], past[0], known[0]) if a is not None)
        t_max = max(c.shape[1] for c in contexts)
        load = min(32, n_rows) * min(1.0, max(t_max, 32) / self.MAX_CONTEXT)
        batch_size = int(np.clip(2 ** round(math.log2(64 / max(load, 0.01))), 4, 64))

        results = []
        start = 0
        while start < len(contexts):
            stop = start + batch_size
            try:
                outs = list(
                    self.model.predict_batch(
                        contexts=contexts[start:stop],
                        horizon=prediction_length,
                        past_only_covariates=past[start:stop],
                        past_future_covariates=known[start:stop],
                    )
                )
            except torch.OutOfMemoryError:
                # That batch size was sized for an 80 GB GPU: halve it.
                if batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                batch_size //= 2
                continue
            # quantiles: (V, H, Q), Q being the canonical deciles
            results.extend(
                torch.from_numpy(np.ascontiguousarray(out.quantiles.transpose(1, 0, 2)))
                for out in outs
            )
            start = stop
        return results
