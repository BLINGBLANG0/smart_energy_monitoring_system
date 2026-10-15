"""Detector alerts -> decision cases (the deployable entry point of the trust layer).

The benchmark scores detectors against the injected events; the decision layer must
instead start from what a deployed system actually has -- the detector's **alerts**.
This module turns a per-row score and a validation-chosen threshold into **alert
segments** (one case per contiguous run of alerts in one household) and, for
evaluation only, matches each segment to the injected event it overlaps:

* a segment that overlaps an event inherits that event's ``type``/``origin`` (the
  ground truth used to score the decision, never shown to the agents);
* a segment that overlaps no event is a **false alarm** (``origin = no_anomaly``),
  for which the correct decision is ``no_action``.

So false alarms, split events and partially-covered events all reach the agents and
the confidence model, as they would in deployment.
"""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd

from energymind import io

HOUSEHOLD_COL = io.HOUSEHOLD_COL
UTC_COL = io.UTC_COL
INTERVAL = pd.Timedelta(minutes=30)
#: Label used for a segment that overlaps no injected event.
NO_ANOMALY = "no_anomaly"
_NAMESPACE = uuid.UUID("6f1c2b4e-9a57-4c1e-8f38-3d5e0a2b7c11")

SEGMENT_COLUMNS = [
    "anomaly_id",
    "household_id",
    "t_start",
    "t_end",
    "n_alerts",
    "peak_score",
]
LABEL_COLUMNS = ["type", "origin", "severity", "variant", "scope"]


def segment_id(household_id: str, t_start: pd.Timestamp) -> str:
    """Deterministic UUID for an alert segment (valid as a Qdrant point id)."""
    return str(uuid.uuid5(_NAMESPACE, f"{household_id}|{pd.Timestamp(t_start).isoformat()}"))


def alert_segments(
    frame: pd.DataFrame, scores: pd.Series, threshold: float, *, max_gap: int = 1
) -> pd.DataFrame:
    """Contiguous alert runs per household (gaps of ``<= max_gap`` intervals are bridged).

    Returns one row per segment with a half-open window ``[t_start, t_end)``.
    """
    ordered = frame[[HOUSEHOLD_COL, UTC_COL]].assign(_score=scores.reindex(frame.index))
    ordered = ordered.sort_values([HOUSEHOLD_COL, UTC_COL])
    rows = []
    for household, group in ordered.groupby(HOUSEHOLD_COL, sort=True):
        alert = (group["_score"].to_numpy(dtype=float) >= threshold) & np.isfinite(
            group["_score"].to_numpy(dtype=float)
        )
        if not alert.any():
            continue
        ts = group[UTC_COL].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
        values = group["_score"].to_numpy(dtype=float)
        idx = np.flatnonzero(alert)
        # split where the time gap between consecutive alerts exceeds max_gap intervals
        gaps = np.diff(ts[idx]) / np.timedelta64(30, "m")
        breaks = np.flatnonzero(gaps > max_gap + 1) + 1
        for run in np.split(idx, breaks):
            start = pd.Timestamp(ts[run[0]]).tz_localize("UTC")
            end = pd.Timestamp(ts[run[-1]]).tz_localize("UTC")
            rows.append(
                {
                    "anomaly_id": segment_id(str(household), start),
                    "household_id": str(household),
                    "t_start": start,
                    "t_end": end + INTERVAL,
                    "n_alerts": int(len(run)),
                    "peak_score": float(np.nanmax(values[run])),
                }
            )
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def match_segments(
    segments: pd.DataFrame, events: pd.DataFrame, tol_intervals: int = 1
) -> pd.DataFrame:
    """Attach the ground truth of the best-overlapping injected event (evaluation only).

    ``events`` is the expanded per-household label frame. A segment matches an event
    of the same household when ``[t_start, t_end)`` overlaps the event window widened
    by ``tol_intervals`` on both sides (the benchmark's tolerance); the event with the
    largest overlap wins. Unmatched segments are false alarms (``origin = no_anomaly``).
    """
    tol = tol_intervals * INTERVAL
    out = segments.copy()
    out["true_anomaly_id"] = None
    for column in LABEL_COLUMNS:
        out[column] = NO_ANOMALY if column in ("type", "origin") else None
    by_household = dict(list(events.groupby(HOUSEHOLD_COL, sort=False)))
    for i, seg in out.iterrows():
        candidates = by_household.get(seg[HOUSEHOLD_COL])
        if candidates is None:
            continue
        lo = (candidates["t_start"] - tol).clip(lower=seg["t_start"])
        hi = (candidates["t_end"] + tol).clip(upper=seg["t_end"])
        overlap = (hi - lo) / INTERVAL
        overlap = overlap.where(overlap > 0)
        if overlap.notna().any():
            best = candidates.loc[overlap.idxmax()]
            out.at[i, "true_anomaly_id"] = best["anomaly_id"]
            for column in LABEL_COLUMNS:
                out.at[i, column] = best[column]
    return out


def segment_split(segments: pd.DataFrame, settings) -> pd.Series:
    """``train`` / ``val`` / ``test`` for each segment from its ``t_start``."""
    from energymind.classify import assign_event_split

    return assign_event_split(segments, settings, None)
