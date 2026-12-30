
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_coordinates.csv"
OUTPUT_IMAGE = PROCESSED_DIR / "coordinate_validation.png"


def main():
    print("\nCOORDINATE VALIDATION")
    print("-" * 40)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required = [
        "track_id", "carriageway",
        "timestamp_seconds", "road_x", "road_y"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Check coordinate bounds.
    outside = df[
        (df["road_x"] < 0) | (df["road_x"] > 999) |
        (df["road_y"] < 0) | (df["road_y"] > 699)
    ]

    print(f"Total records: {len(df)}")
    print(f"Records outside bird's-eye bounds: {len(outside)}")

    # Plot vehicle trajectories.
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    for axis, side in zip(axes, ["LEFT", "RIGHT"]):
        side_df = df[df["carriageway"].str.upper() == side]

        for track_id, track in side_df.groupby("track_id"):
            track = track.sort_values("timestamp_seconds")

            axis.plot(
                track["road_x"],
                track["road_y"],
                marker=".",
                markersize=3,
                linewidth=1,
                alpha=0.7
            )

        axis.set_title(f"{side} Carriageway")
        axis.set_xlabel("Bird's-eye X")
        axis.set_ylabel("Bird's-eye Y")
        axis.set_xlim(0, 999)
        axis.set_ylim(699, 0)
        axis.grid(True)

    fig.suptitle("Vehicle Trajectory Validation")
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=150)
    plt.close()

    print(f"\nValidation image saved: {OUTPUT_IMAGE}")

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
