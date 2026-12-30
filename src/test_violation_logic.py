# FILE: src/test_violation_logic.py

import pandas as pd

from src.detect_violations import detect_events

def row(track, timestamp, speed):
    return {
        "track_id": track,
        "timestamp_seconds": timestamp,
        "carriageway": "LEFT",
        "estimated_speed_kmh": speed,
        "calibration_confidence": "UNVERIFIED"
    }

def main():
    sample = pd.DataFrame([
        # Valid event: three consecutive readings.
        row(1, 1.0, 92),
        row(1, 1.5, 95),
        row(1, 2.0, 89),

        # Isolated overspeed: must be rejected.
        row(2, 1.0, 91),

        # Separated overspeed readings: must be rejected.
        row(3, 1.0, 90),
        row(3, 5.0, 94),

        # Two separate valid events for the same track.
        row(4, 1.0, 90),
        row(4, 1.5, 92),
        row(4, 2.0, 70),
        row(4, 3.0, 95),
        row(4, 3.5, 98),

        # Normal speeds.
        row(5, 1.0, 50),
        row(5, 1.5, 60),

        # Missing speed must be ignored.
        row(6, 1.0, None),
        row(6, 1.5, 95),
    ])

    events = detect_events(
        sample,
        limit=80,
        required=2,
        max_gap=2.0
    )

    assert len(events) == 3, (
        f"Expected 3 events, received {len(events)}"
    )

    track_1 = events[events["track_id"] == 1]
    track_4 = events[events["track_id"] == 4]

    assert len(track_1) == 1
    assert len(track_4) == 2

    assert round(float(track_1.iloc[0]["peak_speed_kmh"]), 1) == 95.0

    empty = detect_events(
        pd.DataFrame(),
        limit=80,
        required=2,
        max_gap=2.0
    )

    assert empty.empty
    assert list(empty.columns) == [
        "track_id",
        "carriageway",
        "start_time_seconds",
        "confirmation_time_seconds",
        "end_time_seconds",
        "peak_speed_kmh",
        "observations",
        "calibration_confidence",
        "event_status"
    ]

    print("PASS: consecutive overspeed accepted.")
    print("PASS: isolated overspeed rejected.")
    print("PASS: separated readings rejected.")
    print("PASS: separate overspeed episodes detected.")
    print("PASS: normal speeds ignored.")
    print("PASS: missing values handled.")
    print("PASS: empty result retains CSV schema.")

if __name__ == "__main__":
    main()