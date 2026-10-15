"""Soft-vote ensemble over standardised members (blueprint Section 8).

Combines detector scores by standardising each per household (robust median/MAD)
and averaging, so members with different scales contribute comparably. The
median/MAD are fitted on the **training** scores only (never on the frame being
scored, which would leak validation/test statistics); households unseen at fit time
(the hold-out) use the pooled training statistics. Only the unsupervised members
are combined: stacking the supervised detector would hide the unsupervised signal
that the paper reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energymind import io
from energymind.detect.base import to_score

HOUSEHOLD_COL = io.HOUSEHOLD_COL


def _robust_stats(values: np.ndarray) -> tuple[float, float]:
    """``(median, 1.4826 * MAD)`` with a std / 1.0 fallback for a zero MAD."""
    v = values[np.isfinite(values)]
    if not v.size:
        return 0.0, 1.0
    med = float(np.median(v))
    scale = 1.4826 * float(np.median(np.abs(v - med)))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.std(v)) or 1.0
    return med, scale


def fit_household_stats(frame: pd.DataFrame, scores: pd.Series) -> dict:
    """Per-household and pooled robust statistics of a member's training scores."""
    per_household = {
        str(household): _robust_stats(scores.loc[group.index].to_numpy(dtype=float))
        for household, group in frame.groupby(HOUSEHOLD_COL, sort=False)
    }
    return {"households": per_household, "pooled": _robust_stats(scores.to_numpy(dtype=float))}


def household_z(frame: pd.DataFrame, scores: pd.Series, stats: dict) -> pd.Series:
    """Standardise ``scores`` with the fitted (training) statistics."""
    households = frame[HOUSEHOLD_COL].astype(str)
    pooled_med, pooled_scale = stats["pooled"]
    med = households.map(lambda h: stats["households"].get(h, stats["pooled"])[0])
    scale = households.map(lambda h: stats["households"].get(h, stats["pooled"])[1])
    med = med.fillna(pooled_med).to_numpy(dtype=float)
    scale = scale.fillna(pooled_scale).to_numpy(dtype=float)
    z = (scores.to_numpy(dtype=float) - med) / scale
    return pd.Series(z, index=scores.index).fillna(0.0)


class EnsembleDetector:
    """Mean of per-household standardised member scores (stats fitted on train)."""

    name = "ensemble"

    def __init__(self, members: list | None = None) -> None:
        if members is None:
            from energymind.detect.iforest import IsolationForestDetector
            from energymind.detect.matrix_profile import MatrixProfileDetector
            from energymind.detect.pyod_models import ECODDetector
            from energymind.detect.rules import Rules

            members = [Rules(), ECODDetector(), MatrixProfileDetector(), IsolationForestDetector()]
        self.members = members
        self.stats: list[dict] = []

    def fit(self, frame: pd.DataFrame) -> EnsembleDetector:
        self.stats = []
        for member in self.members:
            member.fit(frame)
            self.stats.append(fit_household_stats(frame, member.score(frame)))
        return self

    def score(self, frame: pd.DataFrame) -> pd.Series:
        if len(self.stats) != len(self.members):
            raise RuntimeError("EnsembleDetector.fit must be called before score")
        total = pd.Series(0.0, index=frame.index, dtype=float)
        for member, stats in zip(self.members, self.stats, strict=True):
            total += household_z(frame, member.score(frame), stats)
        return to_score(total.to_numpy(), frame.index)
