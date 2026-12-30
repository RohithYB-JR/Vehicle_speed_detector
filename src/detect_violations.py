# FILE: src/detect_violations.py

import pandas as pd
from config import settings


EVENT_COLUMNS = [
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


def detect_events(df, limit, required=2, max_gap=2.0):
    events = []

    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    df = df.copy()

    df["estimated_speed_kmh"] = pd.to_numeric(
        df["estimated_speed_kmh"], errors="coerce"
    )
    df["timestamp_seconds"] = pd.to_numeric(
        df["timestamp_seconds"], errors="coerce"
    )

    df = df.dropna(
        subset=["track_id", "timestamp_seconds", "estimated_speed_kmh"]
    )

    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("timestamp_seconds")

        run = []

        for row in group.itertuples(index=False):
            is_over = row.estimated_speed_kmh > limit

            if not is_over:
                if len(run) >= required:
                    events.append(make_event(track_id, run))
                run = []
                continue

            if run:
                gap = row.timestamp_seconds - run[-1].timestamp_seconds

                if gap > max_gap:
                    if len(run) >= required:
                        events.append(make_event(track_id, run))
                    run = []

            run.append(row)

        if len(run) >= required:
            events.append(make_event(track_id, run))

    return pd.DataFrame(events, columns=EVENT_COLUMNS)


def make_event(track_id, run):
    peak = max(row.estimated_speed_kmh for row in run)

    confidences = [
        getattr(row, "calibration_confidence", "UNVERIFIED")
        for row in run
    ]

    confidence = (
        "VERIFIED"
        if confidences and all(value == "VERIFIED" for value in confidences)
        else "UNVERIFIED"
    )

    return {
        "track_id": track_id,
        "carriageway": run[0].carriageway,
        "start_time_seconds": run[0].timestamp_seconds,
        "confirmation_time_seconds": run[1].timestamp_seconds,
        "end_time_seconds": run[-1].timestamp_seconds,
        "peak_speed_kmh": peak,
        "observations": len(run),
        "calibration_confidence": confidence,
        "event_status": (
            "CONFIRMED_EXPERIMENTAL"
            if confidence != "VERIFIED"
            else "CONFIRMED"
        )
    }


def main():
    source = settings.PROCESSED_DIR / "continuous_speed_final.csv"
    output = settings.PROCESSED_DIR / "violation_events_final.csv"

    if not source.exists():
        raise FileNotFoundError(
            f"Speed CSV not found: {source}. Run the speed estimator first."
        )

    df = pd.read_csv(source)

    events = detect_events(
        df,
        limit=settings.SPEED_LIMIT_KMH,
        required=getattr(
            settings, "VIOLATION_CONSECUTIVE_OBSERVATIONS", 2
        ),
        max_gap=getattr(
            settings, "VIOLATION_MAX_OBSERVATION_GAP_SECONDS", 2.0
        )
    )

    events.to_csv(output, index=False)

    print("\nVIOLATION ANALYSIS")
    print("=" * 40)
    print("Confirmed experimental events:", len(events))
    print("Output:", output)

    if events.empty:
        print("No qualifying overspeed events found.")
    else:
        print(events.to_string(index=False))

    print(
        "\nNote: These are experimental detections, not "
        "certified traffic-enforcement evidence."
    )


if __name__ == "__main__":
    main()