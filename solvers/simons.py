"""Simons solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``simons.forecast_series``

As fev-bench's Simons-297M entry, the targets of a window are forecast
jointly (in groups of at most 32), with ``hist_covars`` as past covariates
and ``future_covars`` as known-future covariates (category codes as values).
The model runs in fp32, with its trunk in bf16 on CUDA.

References
----------
    https://github.com/Abel-ai-lab/Simons
"""

from collections.abc import Sequence

import numpy as np
import torch
from simons import QUANTILES, Simons, forecast_series

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.covariates import Covariates


class Solver(BaseTSFMSolver):
    """Abel AI Lab Simons-297M zero-shot solver."""

    name = "Simons"

    # The PyPI package named "simons" is an unrelated project.
    requirements = [
        "pip::simons @ git+https://github.com/Abel-ai-lab/Simons.git@v0.1.0"
    ]

    sampling_strategy = "run_once"

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self) -> str:
        return "abel-lab/Simons-297M"

    def load_model(self, device, dtype):
        return Simons.from_pretrained(self.model_id, device=device)

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        return QUANTILES

    def forecast_batch(
        self,
        inputs: list[torch.Tensor],
        covariates: Sequence[Covariates],
        prediction_length: int,
    ) -> list[torch.Tensor]:
        series = [inp.numpy().T for inp in inputs]  # (V, T)
        known = [
            None if cov.future_covars is None else np.asarray(cov.future_covars[0]).T
            for cov in covariates
        ]
        past = [
            None if cov.hist_covars is None else np.asarray(cov.hist_covars[0]).T
            for cov in covariates
        ]
        outputs = forecast_series(
            self.model,
            series,
            prediction_length,
            future_covariates=known,
            past_covariates=past,
            shared_categories=False,
            batch_size=256,
        )
        # (V, H, Q) -> (H, V, Q), quantiles sorted as fev-bench's wrapper
        return [
            torch.from_numpy(np.sort(out, axis=-1)).permute(1, 0, 2) for out in outputs
        ]
