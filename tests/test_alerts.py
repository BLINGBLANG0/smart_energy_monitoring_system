"""Alert segmentation and ground-truth matching (decision cases from detector alerts)."""

from __future__ import annotations

import uuid

import pandas as pd

from energymind.alerts import NO_ANOMALY, alert_segments, match_segments, segment_id

INTERVAL = pd.Timedelta(minutes=30)
T0 = pd.Timestamp("2020-11-01 06:00", tz="UTC")


def _frame(n: int = 20, households=("A",)) -> pd.DataFrame:
    rows = [
        {"household_id": hh, "ts_utc": T0 + INTERVAL * i} for hh in households for i in range(n)
    ]
    return pd.DataFrame(rows)


def _event(household: str, start: int, end: int, **extra) -> dict:
    row = {
        "anomaly_id": f"e-{household}-{start}",
        "household_id": household,
        "t_start": T0 + INTERVAL * start,
        "t_end": T0 + INTERVAL * end,
        "type": "dropout",
        "origin": "data_quality",
        "severity": "low",
        "variant": "naive",
        "scope": "single",
    }
    row.update(extra)
    return row


def test_segments_bridge_short_gaps_and_split_long_ones():
    frame = _frame()
    scores = pd.Series(0.0, index=frame.index)
    scores[[3, 4, 6, 12]] = 5.0  # 3-4-6 bridge a 1-interval gap; 12 stands alone
    segments = alert_segments(frame, scores, threshold=1.0, max_gap=1)
    assert len(segments) == 2
    first, second = segments.iloc[0], segments.iloc[1]
    assert first["t_start"] == T0 + 3 * INTERVAL
    assert first["t_end"] == T0 + 7 * INTERVAL  # half-open: last alert + one interval
    assert first["n_alerts"] == 3
    assert second["n_alerts"] == 1


def test_segments_are_per_household_with_uuid_ids():
    frame = _frame(households=("A", "B"))
    scores = pd.Series(0.0, index=frame.index)
    scores[frame.index[(frame.household_id == "B") & (frame.index % 20 == 5)]] = 9.0
    segments = alert_segments(frame, scores, threshold=1.0)
    assert list(segments["household_id"]) == ["B"]
    # deterministic and valid as a Qdrant point id
    sid = segments["anomaly_id"].iloc[0]
    assert uuid.UUID(sid)
    assert sid == segment_id("B", T0 + 5 * INTERVAL)


def test_matching_labels_true_events_and_false_alarms():
    frame = _frame()
    scores = pd.Series(0.0, index=frame.index)
    scores[[4, 5, 15]] = 5.0
    segments = alert_segments(frame, scores, threshold=1.0)
    events = pd.DataFrame([_event("A", 5, 9, origin="adversarial", type="replay")])
    matched = match_segments(segments, events, tol_intervals=1)
    hit, miss = matched.iloc[0], matched.iloc[1]
    assert hit["origin"] == "adversarial" and hit["type"] == "replay"
    assert hit["true_anomaly_id"] == "e-A-5"
    assert miss["origin"] == NO_ANOMALY and miss["true_anomaly_id"] is None


def test_matching_respects_household_and_picks_largest_overlap():
    frame = _frame(households=("A", "B"))
    scores = pd.Series(0.0, index=frame.index)
    a_rows = frame.index[frame.household_id == "A"]
    scores[a_rows[2:12]] = 5.0  # one long segment on A
    segments = alert_segments(frame, scores, threshold=1.0)
    events = pd.DataFrame(
        [
            _event("A", 2, 4, type="noise_burst"),  # overlap 2
            _event("A", 5, 12, type="stuck_at"),  # overlap 7 -> wins
            _event("B", 2, 12, type="dropout"),  # other household: ignored
        ]
    )
    matched = match_segments(segments, events)
    assert matched["type"].iloc[0] == "stuck_at"
