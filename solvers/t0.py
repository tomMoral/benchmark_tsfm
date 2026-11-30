"""t0 solver for the TSFM benchmark (local inference).

Directly supports:
  - forecasting : zero-shot via ``T0Forecaster.predict``

As fev-bench's t0-gamma entry, each target channel is forecast on its own,
with the known covariates over the history and the horizon and the past-only
ones as historical rows. Without covariates, ``cross_inference`` series are
forecast jointly as variates of one group. The A2 adjustments (trim leading
missing values, symmetric averaging, non-negative clipping, integer
snapping) are on.

References
----------
    https://github.com/theforecastingcompany/t0
"""

import os
import sys
from collections.abc import Sequence

import numpy as np
import torch
from t0 import MaskType, T0Forecaster, TimeSeries, VariateType, batch_series

from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.covariates import Covariates
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS

# Deterministic cuBLAS: integer snapping turns kernel noise into whole-unit flips.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

A2 = dict.fromkeys(
    (
        "trim_leading_missing",
        "symmetric_averaging",
        "clip_nonnegative",
        "snap_integers",
    ),
    True,
)


class Solver(BaseTSFMSolver):
    """The Forecasting Company t0 zero-shot solver.

    Parameters
    ----------
    checkpoint : str
        Model generation, e.g. "t0-gamma".
    cross_learning : bool
        Forecast ``cross_inference`` series jointly when the task has no
        covariates. Each batch then holds one window per series.
    """

    name = "T0"

    requirements = ["pip::tfc-t0[torch]>=0.6.0"]

    sampling_strategy = "run_once"

    # The windows of one distance to the end go together to forecast_batch,
    # which splits them as fev-bench.
    inference_batch_size = sys.maxsize
    MAX_CONTEXT = 8192
    BATCH_ROWS = 32
    CROSS_INFERENCE = 64

    parameters = {
        "checkpoint": ["t0-gamma"],
        "cross_learning": [True],
    }

    @property
    def supported_tasks(self):
        return {"forecasting"}

    @property
    def model_id(self) -> str:
        return f"theforecastingcompany/{self.checkpoint}"

    def load_model(self, device, dtype):
        torch.use_deterministic_algorithms(True, warn_only=True)
        return T0Forecaster.from_pretrained(self.model_id).to(device).eval()

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        return CANONICAL_QUANTILE_LEVELS

    def forecast_batch(
        self,
        inputs: list[torch.Tensor],
        covariates: Sequence[Covariates],
        prediction_length: int,
    ) -> list[torch.Tensor]:
        device = next(self.model.parameters()).device
        levels = list(self.quantile_levels)
        # One row per (window, target channel), the input's channel order.
        rows = [
            (i, c, inp[-self.MAX_CONTEXT :, c].numpy())
            for i, inp in enumerate(inputs)
            for c in range(inp.shape[1])
        ]
        cov = covariates[0]
        has_cov = cov.hist_covars is not None or cov.future_covars is not None

        out = []
        if not has_cov and self.cross_learning:
            # Each group is one series whose variates are the windows' targets.
            for start in range(0, len(rows), self.CROSS_INFERENCE):
                members = [
                    ctx for _, _, ctx in rows[start : start + self.CROSS_INFERENCE]
                ]
                width = max(len(ctx) for ctx in members)
                block = np.full((len(members), width), np.nan, np.float32)
                for r, ctx in enumerate(members):
                    block[r, width - len(ctx) :] = ctx
                context, mask, group_ids = batch_series([block])
                out.append(
                    self._predict(
                        context.to(device),
                        prediction_length,
                        levels,
                        mask=mask.to(device),
                        group_ids=group_ids.to(device),
                    )
                )
        elif not has_cov:
            for start in range(0, len(rows), self.BATCH_ROWS):
                context, mask, group_ids = batch_series(
                    [ctx for _, _, ctx in rows[start : start + self.BATCH_ROWS]]
                )
                out.append(
                    self._predict(
                        context.to(device),
                        prediction_length,
                        levels,
                        mask=mask.to(device),
                        group_ids=group_ids.to(device),
                    )
                )
        else:
            n_rows = 1 + sum(
                np.shape(f[0])[1]
                for f in (cov.hist_covars, cov.future_covars)
                if f is not None
            )
            per_batch = max(1, self.BATCH_ROWS // n_rows)
            for start in range(0, len(rows), per_batch):
                chunk = [
                    self._series(ctx, covariates[i], prediction_length)
                    for i, _, ctx in rows[start : start + per_batch]
                ]
                batch = TimeSeries.batch(chunk).to(device)
                out.append(
                    self._predict(
                        batch,
                        prediction_length,
                        levels,
                        context_length=batch.seq_len - prediction_length,
                    )
                )
        quantiles = np.concatenate(out)  # (rows, H, Q)

        results = [
            np.empty((prediction_length, inp.shape[1], len(levels)), np.float32)
            for inp in inputs
        ]
        for (i, c, _), q in zip(rows, quantiles):
            results[i][:, c] = q
        return [torch.from_numpy(r) for r in results]

    def _predict(self, model_input, horizon, levels, **kwargs) -> np.ndarray:
        with torch.inference_mode():
            forecast = self.model.predict(
                model_input, horizon=horizon, quantile_levels=levels, **A2, **kwargs
            )
        return forecast.quantiles.float().cpu().numpy()

    @staticmethod
    def _series(target: np.ndarray, cov: Covariates, horizon: int) -> TimeSeries:
        """One target row with its known and past-only covariates."""
        n_ctx = len(target)
        known = None
        if cov.future_covars is not None:
            rows = np.asarray(cov.future_covars[0], np.float32).T[
                :, -(n_ctx + horizon) :
            ]
            known = torch.from_numpy(np.ascontiguousarray(rows))[None]
        series = TimeSeries.from_array(
            torch.from_numpy(np.asarray(target, np.float32))[None],
            future_covariates=known,
            horizon=horizon,
        )
        if cov.hist_covars is None:
            return series

        # Past-only rows are MISSING over the horizon and on their own gaps.
        values = np.asarray(cov.hist_covars[0], np.float32).T[:, -n_ctx:]
        width = series.seq_len
        hist = torch.zeros((len(values), width), dtype=torch.float32)
        hist[:, :n_ctx] = torch.from_numpy(np.nan_to_num(values, nan=0.0))
        mask = torch.full((len(values), width), MaskType.MISSING, dtype=torch.int8)
        mask[:, :n_ctx] = torch.where(
            torch.from_numpy(np.isnan(values)),
            torch.tensor(MaskType.MISSING, dtype=torch.int8),
            torch.tensor(MaskType.VALID, dtype=torch.int8),
        )
        return TimeSeries(
            variates=torch.cat([series.variates, hist]),
            mask=torch.cat([series.mask, mask]),
            group_ids=torch.cat(
                [series.group_ids, torch.zeros_like(mask, dtype=torch.long)]
            ),
            variate_type=torch.cat(
                [
                    series.variate_type,
                    torch.full_like(mask, VariateType.HISTORICAL, dtype=torch.long),
                ]
            ),
        )
