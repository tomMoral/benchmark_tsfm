"""REVE, an EEG foundation model, as a frozen encoder for classification.

REVE embeds each patch of each channel with the 3D position of its electrode,
so it takes any montage of monopolar 10-20 electrodes, named by the EEG
datasets' ``ch_names``. Bipolar derivations have no single position, so
those datasets are skipped. Windows are resampled to 200 Hz, the rate of its
pretraining, and scaled as set by ``normalization``. Their tokens are pooled
into one embedding as set by ``pooler``, and a linear probe classifies it.

References:
    https://huggingface.co/brain-bzh/reve-base
    https://arxiv.org/abs/2510.21585
    https://github.com/braindecode/OpenEEGBench
"""

import numpy as np
import torch
from braindecode.models import REVE

from benchmark_utils.adapters import POOLERS
from benchmark_utils.base_solver import BaseTSFMSolver
from benchmark_utils.eeg import resample

REVE_SFREQ = 200
# µV divided by these, as in REVE's own downstream evaluation.
SCALES = {"divide_by_100": 100.0, "divide_by_1000": 1000.0}


class Solver(BaseTSFMSolver):
    """REVE frozen encoder with a linear probe.

    Parameters
    ----------
    checkpoint : str
        Hugging Face repository of the pretrained weights.
    normalization : {"divide_by_100", "divide_by_1000", "window_zscore"}
        "divide_by_100" and "divide_by_1000" divide the µV by a constant, as
        REVE's own evaluation ("divide_by_1000" for mental arithmetic, its
        default here). "window_zscore" z-scores each window over its
        channels and times and clips it at 15, as Open EEG Bench; it removes
        the differences of power between windows.
    pooler : {"mean", "max", "last", "flatten", "query"}
        "mean", "max" and "last" pool the tokens of each channel over time
        with the shared ``POOLERS`` (C * D features), as the other foundation
        models. Two are REVE's own: "flatten" keeps every token (C * P * D,
        the REVE paper's linear probing without pooling) and "query" pools all
        tokens with the attention of REVE's pretrained query token (D, its
        linear probing with pooling).
    batch_size : int
        Number of windows per forward pass.
    """

    name = "REVE"

    requirements = ["pip::braindecode[hub]"]

    parameters = {
        "checkpoint": ["brain-bzh/reve-base"],
        "normalization": ["divide_by_1000"],
        "pooler": ["mean"],
        "batch_size": [64],
    }

    @property
    def supported_tasks(self):
        return {"classification"}

    def skip(self):
        reason = super().skip()
        meta = getattr(self.dataset_, "meta", {})
        if reason is None and meta.get("modality") != "eeg":
            reason = f"{self.name} needs EEG electrode names"
        elif reason is None and meta.get("bipolar"):
            reason = f"{self.name} needs monopolar electrodes"
        return reason

    @property
    def model_id(self):
        return (self.checkpoint, tuple(self.meta["ch_names"]), len(self.X_train[0]))

    def load_model(self, device, dtype):
        window = np.asarray(self.X_train[0]).T
        model = REVE.from_pretrained(
            self.checkpoint,
            n_outputs=self.meta["n_classes"],
            n_chans=len(self.meta["ch_names"]),
            n_times=resample(window, self.meta["sfreq"], REVE_SFREQ).shape[-1],
            sfreq=REVE_SFREQ,
            chs_info=[{"ch_name": name} for name in self.meta["ch_names"]],
            # Loads the pretrained query token of the "query" pooler.
            attention_pooling=True,
        )
        return model.to(device).eval()

    def embed_batch(self, inputs):
        if self.normalization != "window_zscore" and self.normalization not in SCALES:
            raise ValueError(
                f"Unknown normalization {self.normalization!r}; "
                f"expected 'window_zscore' or one of {sorted(SCALES)}"
            )
        if self.pooler not in (*POOLERS, "flatten", "query"):
            raise ValueError(
                f"Unknown pooler {self.pooler!r}; "
                f"expected one of {[*POOLERS, 'flatten', 'query']}"
            )
        pooler = POOLERS[self.pooler]() if self.pooler in POOLERS else None
        results = []
        for i in range(0, len(inputs), self.batch_size):
            x = torch.stack(inputs[i : i + self.batch_size]).float().numpy()
            x = resample(x.transpose(0, 2, 1), self.meta["sfreq"], REVE_SFREQ)
            x = torch.from_numpy(np.ascontiguousarray(x)).float().to(self.device)
            if self.normalization == "window_zscore":
                mean = x.mean(dim=(1, 2), keepdim=True)
                std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-10)
                x = ((x - mean) / std).clamp(-15, 15)
            else:
                x = x / SCALES[self.normalization]
            with torch.no_grad():
                tokens = self.model(x, return_features=True)["features"]  # (B, C, P, D)
                if self.pooler == "query":
                    tokens = self.model._attention_pooling(tokens)  # (B, D)
            tokens = tokens.cpu().numpy()
            if pooler is not None:
                # (B, C, P, D) -> (B, P, C, D), the poolers' convention -> (B, C, D)
                tokens = pooler.pool(tokens.transpose(0, 2, 1, 3))
            emb = tokens.reshape(len(tokens), -1)
            results.extend(torch.from_numpy(row) for row in emb)
        return results
