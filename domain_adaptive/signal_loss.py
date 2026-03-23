from __future__ import annotations

import numpy as np
import pandas as pd


class SignalLoss:
    """Randomly drop pulses to mimic loss/missing detections."""

    def __init__(self, loss_rate: float = 0.1):
        self.loss_rate = float(loss_rate)

    def transform(self, df: pd.DataFrame, loss_rate: float | None = None) -> pd.DataFrame:
        rate = self.loss_rate if loss_rate is None else float(loss_rate)
        rate = float(np.clip(rate, 0.0, 0.95))
        keep_mask = np.random.random(len(df)) > rate
        return df[keep_mask].reset_index(drop=True)

