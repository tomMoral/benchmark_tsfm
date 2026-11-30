"""Chronos-Bolt solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``ChronosBoltPipeline.predict_quantiles``

Chronos-Bolt is univariate: each channel of a window is its own series.
The pipeline rolls out horizons beyond 64 steps on its median forecast.

References
----------
    https://github.com/amazon-science/chronos-forecasting
"""

import logging

import torch
from chronos import ChronosBoltPipeline

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    """Chronos-Bolt zero-shot solver.

    Parameters
    ----------
    model_size : str
        Chronos-Bolt variant: "tiny", "mini", "small", "base".
    """

    name = "ChronosBolt"

    requirements = ["pip::chronos-forecasting>=2.2,<3"]

    sampling_strategy = "run_once"

    parameters = {
        "model_size": ["base"],
        "inference_batch_size": [256],
    }

    test_config = {
        "model_size": "tiny",
    }

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self) -> str:
        return f"amazon/chronos-bolt-{self.model_size}"

    def load_model(self, device, dtype):
        # Warns at every call with a horizon above 64 steps.
        logging.getLogger("chronos").setLevel(logging.ERROR)
        return ChronosBoltPipeline.from_pretrained(self.model_id, device_map=device)

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(self, inputs, covariates, prediction_length):
        # One univariate series per (window, channel), left-padded with NaN.
        series = [inp[:, c].float() for inp in inputs for c in range(inp.shape[1])]
        chunks, start, rows = [], 0, self.inference_batch_size
        while start < len(series):
            try:
                with torch.no_grad():
                    q, _ = self.model.predict_quantiles(
                        series[start : start + rows],
                        prediction_length=prediction_length,
                        quantile_levels=list(self.quantile_levels),
                    )
            except torch.OutOfMemoryError:
                if rows == 1:
                    raise
                torch.cuda.empty_cache()
                rows //= 2
                continue
            chunks.append(q.float().cpu())
            start += rows
        quantiles = torch.cat(chunks)
        # quantiles: (rows, H, Q) -> one (H, C, Q) tensor per window
        out, start = [], 0
        for inp in inputs:
            n = inp.shape[1]
            out.append(quantiles[start : start + n].permute(1, 0, 2).float().cpu())
            start += n
        return out
