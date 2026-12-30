
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "vehicle_positions.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD POSITION HISTORY
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

if df.empty:
    raise ValueError("The position history CSV is empty.")

required_columns = [
    "timestamp_seconds",
    "track_id",
    "carriageway",
    "center_x",
    "bottom_y"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing CSV column: {column}")

print("Position history loaded successfully.")
print("Total records:", len(df))
print("Unique track IDs:", df["track_id"].nunique())

# --------------------------------------------------
# 3. TRAJECTORY PLOTTING FUNCTION
# --------------------------------------------------

def plot_trajectories(data, title, output_path):

    plt.figure(figsize=(14, 8))

    for track_id, vehicle_data in data.groupby("track_id"):

        vehicle_data = vehicle_data.sort_values(
            "timestamp_seconds"
        )

        x = vehicle_data["center_x"]
        y = vehicle_data["bottom_y"]

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=f"ID {track_id}"
        )

        # Mark the final recorded position
        plt.scatter(
            x.iloc[-1],
            y.iloc[-1],
            marker="x",
            s=70
        )

    plt.title(title)
    plt.xlabel("Horizontal Position (pixels)")
    plt.ylabel("Vertical Position (pixels)")

    # Image coordinates normally increase downwards.
    # Invert Y so the plot resembles the video image.
    plt.gca().invert_yaxis()

    plt.grid(True, alpha=0.3)

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize="small"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# 4. ALL VEHICLE TRAJECTORIES
# --------------------------------------------------

plot_trajectories(
    df,
    "Vehicle Trajectories - Both Carriageways",
    OUTPUT_DIR / "all_vehicle_trajectories.png"
)

# --------------------------------------------------
# 5. LEFT CARRIAGEWAY
# --------------------------------------------------

left_data = df[df["carriageway"] == "LEFT"]

if not left_data.empty:

    plot_trajectories(
        left_data,
        "Vehicle Trajectories - Left Carriageway",
        OUTPUT_DIR / "left_vehicle_trajectories.png"
    )

else:
    print("No LEFT carriageway records found.")

# --------------------------------------------------
# 6. RIGHT CARRIAGEWAY
# --------------------------------------------------

right_data = df[df["carriageway"] == "RIGHT"]

if not right_data.empty:

    plot_trajectories(
        right_data,
        "Vehicle Trajectories - Right Carriageway",
        OUTPUT_DIR / "right_vehicle_trajectories.png"
    )

else:
    print("No RIGHT carriageway records found.")

print("\nTrajectory visualization completed.")
