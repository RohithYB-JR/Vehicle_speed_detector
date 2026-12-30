
from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

SPEED_FILE = DATA_DIR / "continuous_speed_final.csv"
VEHICLE_FILE = DATA_DIR / "vehicle_summary_all.csv"
REPEATED_FILE = DATA_DIR / "vehicle_summary_repeated.csv"
DETECTION_FILE = DATA_DIR / "tracking_detections_final.csv"
VIOLATION_FILE = DATA_DIR / "violation_events_final.csv"
SUMMARY_FILE = DATA_DIR / "dashboard_summary.json"

CLASS_NAMES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Vehicle Speed Estimation",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def load_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data
def load_json(path):
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


speed_df = load_csv(SPEED_FILE)
vehicle_df = load_csv(VEHICLE_FILE)
repeated_df = load_csv(REPEATED_FILE)
detection_df = load_csv(DETECTION_FILE)
violation_df = load_csv(VIOLATION_FILE)
summary = load_json(SUMMARY_FILE)


# ---------------------------------------------------------
# VALIDATE REQUIRED FILES
# ---------------------------------------------------------

st.title("Vehicle Speed Estimation System")
st.caption(
    "Computer vision-based vehicle detection, tracking "
    "and experimental speed estimation"
)

missing_files = []

for path in [
    SPEED_FILE,
    VEHICLE_FILE,
    REPEATED_FILE,
    DETECTION_FILE,
    VIOLATION_FILE,
    SUMMARY_FILE
]:
    if not path.exists():
        missing_files.append(path.name)

if missing_files:
    st.error("Some required project output files are missing:")
    for filename in missing_files:
        st.write(f"- {filename}")
    st.stop()

if speed_df is None or speed_df.empty:
    st.error("No speed observations are available.")
    st.stop()

if vehicle_df is None or vehicle_df.empty:
    st.error("Vehicle summary data is empty.")
    st.stop()

required_columns = [
    "track_id",
    "estimated_speed_kmh",
    "timestamp_seconds",
    "carriageway"
]

missing_columns = [
    column for column in required_columns
    if column not in speed_df.columns
]

if missing_columns:
    st.error(f"Missing speed CSV columns: {missing_columns}")
    st.stop()


# ---------------------------------------------------------
# DATA CLEANING FOR DISPLAY
# ---------------------------------------------------------

speed_df = speed_df.copy()
vehicle_df = vehicle_df.copy()

speed_df["estimated_speed_kmh"] = pd.to_numeric(
    speed_df["estimated_speed_kmh"], errors="coerce"
)

speed_df["timestamp_seconds"] = pd.to_numeric(
    speed_df["timestamp_seconds"], errors="coerce"
)

speed_df["track_id"] = pd.to_numeric(
    speed_df["track_id"], errors="coerce"
)

speed_df = speed_df.dropna(
    subset=["estimated_speed_kmh", "track_id"]
)

vehicle_df["average_speed_kmh"] = pd.to_numeric(
    vehicle_df["average_speed_kmh"], errors="coerce"
)

vehicle_df["maximum_speed_kmh"] = pd.to_numeric(
    vehicle_df["maximum_speed_kmh"], errors="coerce"
)

vehicle_df["track_id"] = pd.to_numeric(
    vehicle_df["track_id"], errors="coerce"
)

if "class_id" in vehicle_df.columns:
    vehicle_df["vehicle_type"] = (
        pd.to_numeric(vehicle_df["class_id"], errors="coerce")
        .map(CLASS_NAMES)
        .fillna("Other")
    )
else:
    vehicle_df["vehicle_type"] = "Unknown"


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Speed Analysis",
        "Vehicle Records",
        "Violations",
        "System Information"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Project status")
st.sidebar.warning("Experimental results")
st.sidebar.write("Calibration: UNVERIFIED")
st.sidebar.write("Inference: ONNX Runtime / CPU")

if st.sidebar.button("Refresh dashboard data"):
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------
# COMMON STATISTICS
# ---------------------------------------------------------

total_vehicles = int(vehicle_df["track_id"].nunique())
total_observations = len(speed_df)

mean_speed = float(speed_df["estimated_speed_kmh"].mean())
median_speed = float(speed_df["estimated_speed_kmh"].median())
maximum_speed = float(speed_df["estimated_speed_kmh"].max())

repeated_vehicles = int(
    (vehicle_df["observation_count"] >= 2).sum()
)

single_vehicles = int(
    (vehicle_df["observation_count"] == 1).sum()
)

if not violation_df.empty and "track_id" in violation_df.columns:
    violation_count = len(violation_df)
else:
    violation_count = 0


# ---------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.info(
        "All displayed speeds are experimental estimates. "
        "Physical calibration has not been independently verified."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Vehicles tracked", f"{total_vehicles:,}")
    col2.metric("Speed observations", f"{total_observations:,}")
    col3.metric("Average speed", f"{mean_speed:.2f} km/h")
    col4.metric("Maximum speed", f"{maximum_speed:.2f} km/h")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Vehicle observation quality")

        quality_data = pd.DataFrame({
            "Observation category": [
                "Repeated observations",
                "Single observation"
            ],
            "Vehicles": [
                repeated_vehicles,
                single_vehicles
            ]
        }).set_index("Observation category")

        st.bar_chart(quality_data)

    with right:
        st.subheader("Speed by carriageway")

        carriageway_data = (
            speed_df.groupby("carriageway")
            .size()
            .rename("Observations")
            .to_frame()
        )

        st.bar_chart(carriageway_data)

    st.divider()

    st.subheader("Vehicle class distribution")

    if "class_id" in speed_df.columns:
        class_data = speed_df.copy()
        class_data["vehicle_type"] = (
            pd.to_numeric(class_data["class_id"], errors="coerce")
            .map(CLASS_NAMES)
            .fillna("Other")
        )

        class_counts = (
            class_data["vehicle_type"]
            .value_counts()
            .rename("Speed observations")
            .to_frame()
        )

        st.bar_chart(class_counts)

    st.subheader("Recent speed observations")

    recent = speed_df.sort_values(
        "timestamp_seconds", ascending=False
    ).head(10)

    display_columns = [
        column for column in [
            "timestamp_seconds",
            "track_id",
            "class_id",
            "carriageway",
            "estimated_speed_kmh",
            "calibration_confidence"
        ]
        if column in recent.columns
    ]

    st.dataframe(
        recent[display_columns],
        width="stretch",
        hide_index=True
    )


# ---------------------------------------------------------
# PAGE 2: SPEED ANALYSIS
# ---------------------------------------------------------

elif page == "Speed Analysis":

    st.header("Speed Analysis")

    st.caption(
        "Distribution of experimental speed observations, "
        "not independently validated road speeds."
    )

    speeds = speed_df["estimated_speed_kmh"].dropna()

    col1, col2, col3 = st.columns(3)

    col1.metric("Mean speed", f"{speeds.mean():.2f} km/h")
    col2.metric("Median speed", f"{speeds.median():.2f} km/h")
    col3.metric("Standard deviation", f"{speeds.std():.2f} km/h")

    st.divider()

    st.subheader("Speed distribution")

    bins = pd.cut(
        speeds,
        bins=10,
        precision=1
    )

    distribution = (
        bins.value_counts(sort=False)
        .rename("Observations")
        .to_frame()
    )

    distribution.index = distribution.index.astype(str)

    st.bar_chart(distribution)

    st.subheader("Speed comparison by carriageway")

    carriageway_stats = (
        speed_df.groupby("carriageway")["estimated_speed_kmh"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
    )

    st.dataframe(
        carriageway_stats,
        width="stretch"
    )

    st.subheader("Highest speed observations")

    top_speeds = speed_df.nlargest(
        15, "estimated_speed_kmh"
    )

    st.dataframe(
        top_speeds[
            [
                "timestamp_seconds",
                "track_id",
                "carriageway",
                "estimated_speed_kmh"
            ]
        ],
        width="stretch",
        hide_index=True
    )


# ---------------------------------------------------------
# PAGE 3: VEHICLE RECORDS
# ---------------------------------------------------------

elif page == "Vehicle Records":

    st.header("Vehicle Records")

    st.write(
        "Explore the vehicle-level speed summaries generated "
        "from the tracking pipeline."
    )

    filtered = vehicle_df.copy()

    col1, col2 = st.columns(2)

    with col1:
        available_sides = sorted(
            filtered["carriageway"].dropna().astype(str).unique()
        )

        selected_sides = st.multiselect(
            "Carriageway",
            available_sides,
            default=available_sides
        )

    with col2:
        available_types = sorted(
            filtered["vehicle_type"].dropna().unique()
        )

        selected_types = st.multiselect(
            "Vehicle type",
            available_types,
            default=available_types
        )

    filtered = filtered[
        filtered["carriageway"].astype(str).isin(selected_sides)
        & filtered["vehicle_type"].isin(selected_types)
    ]

    if "average_speed_kmh" in filtered.columns:
        minimum = float(filtered["average_speed_kmh"].min())
        maximum = float(filtered["average_speed_kmh"].max())

        if pd.notna(minimum) and pd.notna(maximum):
            if minimum < maximum:
                speed_range = st.slider(
                    "Average speed range (km/h)",
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=(float(minimum), float(maximum))
                )

                filtered = filtered[
                    filtered["average_speed_kmh"].between(
                        speed_range[0], speed_range[1]
                    )
                ]

    st.metric("Vehicles matching filters", len(filtered))

    preferred_columns = [
        "track_id",
        "vehicle_type",
        "carriageway",
        "observation_count",
        "average_speed_kmh",
        "median_speed_kmh",
        "maximum_speed_kmh",
        "observation_span_seconds",
        "duration_seconds",
        "data_quality",
        "calibration_confidence"
    ]

    display_columns = [
        column for column in preferred_columns
        if column in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].sort_values(
            "average_speed_kmh",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )

    csv_data = filtered[display_columns].to_csv(index=False)

    st.download_button(
        "Download filtered vehicle records",
        data=csv_data,
        file_name="filtered_vehicle_records.csv",
        mime="text/csv"
    )


# ---------------------------------------------------------
# PAGE 4: VIOLATIONS
# ---------------------------------------------------------

elif page == "Violations":

    st.header("Experimental Overspeed Analysis")

    st.warning(
        "This section reports events detected by the experimental "
        "overspeed logic. It is not a certified traffic-enforcement system."
    )

    if violation_df.empty:
        st.info(
            "No qualifying overspeed events were detected "
            "in the current processed video."
        )

        st.metric("Qualifying events", 0)

    else:
        st.metric("Qualifying events", len(violation_df))

        st.dataframe(
            violation_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download violation event records",
            data=violation_df.to_csv(index=False),
            file_name="experimental_violation_events.csv",
            mime="text/csv"
        )

    st.caption(
        "Zero detected events does not establish that no vehicles "
        "exceeded the speed limit."
    )


# ---------------------------------------------------------
# PAGE 5: SYSTEM INFORMATION
# ---------------------------------------------------------

elif page == "System Information":

    st.header("System Information")

    st.subheader("Project pipeline")

    pipeline = [
        "Video input",
        "YOLO11 vehicle detection",
        "ByteTrack vehicle tracking",
        "Road region identification",
        "Vehicle bottom-centre localization",
        "Perspective transformation",
        "Experimental speed estimation",
        "Overspeed event analysis",
        "CSV and dashboard output"
    ]

    for index, step in enumerate(pipeline, start=1):
        st.write(f"{index}. {step}")

    st.divider()

    st.subheader("Calibration assumptions")

    calibration_data = {
        "Lane width": "3.5 metres (assumed)",
        "Lanes per carriageway": "3 (assumed)",
        "Carriageway width": "10.5 metres (calculated)",
        "Longitudinal reference": "9.0 metres (assumed)",
        "Calibration status": "ASSUMED_REFERENCE",
        "Calibration confidence": "UNVERIFIED"
    }

    st.table(
        pd.DataFrame(
            calibration_data.items(),
            columns=["Parameter", "Value"]
        )
    )

    st.subheader("Processing information")

    st.write("Detection model: YOLO11n ONNX")
    st.write("Inference provider: ONNX Runtime CPU")
    st.write("Tracking algorithm: ByteTrack")
    st.write("Speed unit: km/h")
    st.write("Source video: IMG_1500.mov")

    st.divider()

    st.subheader("Current limitations")

    limitations = [
        "Physical calibration has not been independently verified.",
        "Speed accuracy has not been measured against ground truth.",
        "Vehicle tracking IDs can fragment.",
        "Some vehicles have only one speed observation.",
        "Detection performance requires manually labelled evaluation.",
        "The system is experimental and not enforcement-grade."
    ]

    for item in limitations:
        st.write(f"- {item}")

    st.divider()

    st.caption(
        "Vehicle Speed Estimation System — Academic Project"
    )
