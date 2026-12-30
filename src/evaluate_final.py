# FILE: src/evaluate_final.py

from pathlib import Path
import pandas as pd
import numpy as np

from config import settings

OUT = settings.PROCESSED_DIR

def load_csv(name):
    path = OUT / name

    if not path.exists():
        print(f"Missing file: {path}")
        return pd.DataFrame()

    return pd.read_csv(path)

def main():
    speed = load_csv("continuous_speed_final.csv")
    detections = load_csv("tracking_detections_final.csv")
    tracks = load_csv("track_lifecycle_final.csv")
    violations = load_csv("violation_events_final.csv")

    lines = []

    def report(text=""):
        print(text)
        lines.append(str(text))

    report("=" * 55)
    report("VEHICLE SPEED ESTIMATION - FINAL EVALUATION")
    report("=" * 55)

    report("\n1. DETECTION")

    if not detections.empty:
        report(f"Total tracked detections: {len(detections)}")
        report(
            "Detections inside ROI: "
            f"{int(detections['inside_roi'].astype(bool).sum())}"
        )
        report(
            "Unique track IDs: {0}".format(
                detections["track_id"].nunique()
            )
        )

        report("\nClass distribution:")
        report(detections["class_id"].value_counts().to_string())

        report("\nCarriageway distribution:")
        report(
            detections["carriageway"]
            .replace("", "OUTSIDE_ROI")
            .value_counts()
            .to_string()
        )
    else:
        report("No detection records available.")

    report("\n2. TRACKING")

    if not tracks.empty:
        durations = pd.to_numeric(
            tracks["duration_seconds"], errors="coerce"
        ).dropna()

        report(f"Total track IDs: {len(tracks)}")

        if not durations.empty:
            report(f"Median duration: {durations.median():.2f} sec")
            report(f"Mean duration: {durations.mean():.2f} sec")
            report(f"Tracks over 2 sec: {(durations > 2).sum()}")
            report(f"Tracks over 4 sec: {(durations > 4).sum()}")

        report(
            "Median frames per track: "
            f"{tracks['frames_seen'].median():.1f}"
        )
    else:
        report("No track lifecycle records available.")

    report("\n3. SPEED ESTIMATION")

    if not speed.empty:
        values = pd.to_numeric(
            speed["estimated_speed_kmh"], errors="coerce"
        ).dropna()

        report(f"Valid speed observations: {len(values)}")
        report(f"Vehicles with speed: {speed['track_id'].nunique()}")

        if not values.empty:
            report(f"Mean speed: {values.mean():.2f} km/h")
            report(f"Median speed: {values.median():.2f} km/h")
            report(f"Minimum speed: {values.min():.2f} km/h")
            report(f"Maximum speed: {values.max():.2f} km/h")
            report(
                f"Above speed limit: "
                f"{(values > settings.SPEED_LIMIT_KMH).sum()}"
            )

        if "calibration_confidence" in speed.columns:
            report("\nCalibration confidence:")
            report(speed["calibration_confidence"].value_counts().to_string())
    else:
        report("No valid speed observations available.")

    report("\n4. VIOLATION DETECTION")

    if not violations.empty:
        report(f"Experimental events: {len(violations)}")
        report(
            f"Peak experimental speed: "
            f"{violations['peak_speed_kmh'].max():.2f} km/h"
        )
    else:
        report("No qualifying overspeed events.")

    report("\n5. LIMITATIONS")
    report("- Calibration assumptions require independent verification.")
    report("- Speed accuracy requires ground-truth comparison.")
    report("- Detection quality requires manually labelled test frames.")
    report("- Results are experimental, not enforcement-grade.")

    report("\n" + "=" * 55)

    report_path = OUT / "final_evaluation_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nReport saved: {report_path}")

if __name__ == "__main__":
    main()