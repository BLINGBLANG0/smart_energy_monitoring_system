"""Seasonal-naive forecast residual (blueprint Section 8, the forecasting baseline).

The forecast for interval ``t`` is the household's own reading one season earlier
(``P[t - season]``, default one day = 48 intervals); the score is the absolute
forecast error in robust units. The robust scale (``1.4826 * MAD`` of the seasonal
differences) is fitted per household on the training rows only, so the score is
time-causal and never sees validation/test statistics. SARIMA is the slower,
optional upgrade of the same idea (``configs/models.yaml``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energymind.detect.base import HOUSEHOLD_COL, UTC_COL, to_score

POWER_COL = "active_power_kw"


def _seasonal_diff(frame: pd.DataFrame, season: int) -> pd.Series:
    """``P[t] - P[t - season]`` per household (rows ordered by time within household)."""
    ordered = frame.sort_values([HOUSEHOLD_COL, UTC_COL])
    lagged = ordered.groupby(HOUSEHOLD_COL, sort=False)[POWER_COL].shift(season)
    return (ordered[POWER_COL] - lagged).reindex(frame.index)


class SeasonalNaive:
    """``|P[t] - P[t - season]| / scale_h`` with ``scale_h`` fitted on train."""

    name = "seasonal_naive"

    def __init__(self, season: int = 48) -> None:
        self.season = int(season)
        self.scale: dict[str, float] = {}
        self.pooled_scale = 1.0

    def fit(self, frame: pd.DataFrame) -> SeasonalNaive:
        diff = _seasonal_diff(frame, self.season)
        scales = {}
        for household, values in diff.groupby(frame[HOUSEHOLD_COL]):
            v = values.dropna().to_numpy(dtype=float)
            if v.size:
                scale = 1.4826 * float(np.median(np.abs(v - np.median(v))))
                if scale > 0:
                    scales[str(household)] = scale
        self.scale = scales
        pooled = diff.dropna().to_numpy(dtype=float)
        if pooled.size:
            mad = 1.4826 * float(np.median(np.abs(pooled - np.median(pooled))))
            self.pooled_scale = mad if mad > 0 else 1.0
        return self

    def score(self, frame: pd.DataFrame) -> pd.Series:
        diff = _seasonal_diff(frame, self.season).abs()
        # households unseen at fit time (the hold-out) use the pooled training scale
        scale = frame[HOUSEHOLD_COL].astype(str).map(self.scale).fillna(self.pooled_scale)
        return to_score((diff / scale).fillna(0.0).to_numpy(), frame.index)
