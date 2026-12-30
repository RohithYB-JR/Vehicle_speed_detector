# Vehicle Speed Estimation System Using Computer Vision

## 1. Project Overview

The Vehicle Speed Estimation System is an academic computer vision project designed to detect vehicles, track their movement, estimate their speeds, and identify potential overspeeding events from recorded traffic videos.

The system uses a fixed elevated camera view and processes road traffic footage using deep-learning-based object detection and multi-object tracking.

It combines vehicle detection, tracking, road-region mapping, perspective transformation, and speed estimation into an integrated processing pipeline. The generated results are stored in structured CSV files and presented through an interactive Streamlit dashboard.

**Project type:** Academic / Applied Computer Vision
**Primary domain:** Artificial Intelligence and Machine Learning
**Programming language:** Python
**Operating environment:** Windows
**Calibration status:** Assumption-based; not independently verified

## 2. Problem Statement

Manual observation of traffic videos makes it difficult to consistently identify vehicles, follow their movement, estimate their speeds, and review potential traffic violations.

This project aims to develop a computer vision-based system that automates these tasks using recorded traffic footage.

The system focuses on fixed-camera highway-like road environments with clearly visible carriageways and road markings.

## 3. Objectives

- Detect vehicles in recorded traffic videos.
- Assign tracking IDs to detected vehicles.
- Identify the road carriageway in which each vehicle is travelling.
- Track vehicle positions across consecutive video frames.
- Apply perspective transformation to map image coordinates into a road-plane representation.
- Estimate vehicle speeds in km/h using temporal position changes.
- Identify potential overspeeding events using configurable rules.
- Store vehicle, tracking, and speed information in CSV files.
- Present processed results through an interactive dashboard.

## 4. System Architecture

The system follows a sequential computer vision pipeline.

```text
Traffic Video Input
        |
        v
Frame Extraction and Resizing
        |
        v
YOLO11n Vehicle Detection
        |
        v
ByteTrack Multi-Object Tracking
        |
        v
Road Region Identification
        |
        v
Vehicle Bottom-Centre Localization
        |
        v
Perspective Transformation
        |
        v
Vehicle Position Estimation
        |
        v
Temporal Speed Estimation
        |
        v
Overspeed Event Detection
        |
        v
CSV and Video Output
        |
        v
Streamlit Dashboard
```

### 4.1 Video Input

The system accepts recorded traffic videos as input. The primary video used for the final processing run was `IMG_1500.mov`.

### 4.2 Vehicle Detection

YOLO11n is used to detect vehicles in video frames.

The system focuses on these vehicle classes:

| Class ID | Vehicle |
|---|---|
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

The detection model is exported to ONNX format for CPU-based inference.

### 4.3 Vehicle Tracking

ByteTrack is used to associate vehicle detections across frames and assign tracking IDs.

These IDs help maintain vehicle identity during processing. However, tracking IDs may fragment when detections are temporarily lost or vehicles are occluded.

### 4.4 Road Region Identification

The road is divided into left and right carriageway regions using manually defined polygon coordinates.

Only detections within the selected road regions are considered for the relevant road-position and speed-processing stages.

### 4.5 Vehicle Position Estimation

The bottom-centre point of each vehicle's bounding box is used as its representative road-contact position.

This point is more suitable for road-plane mapping than the centre of the bounding box.

### 4.6 Perspective Transformation

A perspective transformation maps image coordinates into a normalized road-plane coordinate representation.

Separate calibration data is maintained for the left and right carriageways.

### 4.7 Speed Estimation

Vehicle movement is measured across time using its transformed road positions.

The distance travelled and elapsed time are used to calculate an experimental speed estimate in kilometres per hour.

Speed smoothing and configurable observation constraints are applied to reduce unstable estimates.

**Important:** The conversion to physical metres currently depends on assumed reference dimensions. Therefore, the displayed speeds are experimental estimates and have not been independently validated against measured vehicle speeds.

### 4.8 Overspeed Detection

The system compares qualifying speed observations against a configurable speed limit.

The current configured limit is 80 km/h. The event logic requires consecutive qualifying observations within a configured time interval before recording an event.

This is experimental event detection, not a certified traffic-enforcement mechanism.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11.9 | Main programming language |
| YOLO11n | Vehicle detection |
| ONNX | Optimized model representation |
| ONNX Runtime | CPU-based model inference |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and image operations |
| NumPy | Numerical computations |
| Pandas | Data processing and CSV management |
| Matplotlib | Data visualization support |
| Streamlit | Interactive dashboard |

## 6. Hardware and Development Environment

The project was developed and tested on a Windows laptop with the following configuration:

- Processor: Intel Pentium Silver N5000
- CPU cores: 4
- RAM: 8 GB
- Graphics: Intel integrated graphics
- GPU acceleration: No CUDA support
- Python: 3.11.9
- Model inference: ONNX Runtime CPU

The system was configured to run without a dedicated NVIDIA GPU.

## 7. Dataset and Video Information

The project uses recorded traffic footage, including locally available and downloaded sample videos.

The primary video used for the final processing run:

| Parameter | Value |
|---|---|
| File | `IMG_1500.mov` |
| Resolution | 3840 × 2160 |
| Frame rate | Approximately 25 FPS |
| Total frames | 7,594 |
| Duration | Approximately 5 minutes 4 seconds |
| Camera type | Fixed |
| Camera view | Elevated oblique |

The initial project scope focuses on daylight traffic footage from divided road environments with visible carriageways and road markings.

## 8. Calibration Method and Assumptions

The system uses perspective transformation and physical reference dimensions to estimate vehicle movement.

The current calibration configuration uses the following assumptions:

| Parameter | Value |
|---|---:|
| Assumed lane width | 3.5 m |
| Assumed lanes per carriageway | 3 |
| Calculated carriageway width | 10.5 m |
| Assumed longitudinal reference distance | 9.0 m |
| Calibration status | ASSUMED_REFERENCE |
| Calibration confidence | UNVERIFIED |

The 9.0 m longitudinal reference is an assumption based on generic road-marking information. Its correspondence to the actual markings and dimensions in the processed footage has not been physically confirmed.

Consequently, the current calibration must not be treated as verified metric calibration.

For reliable physical speed measurement, the reference dimensions must be confirmed from the actual road environment, and the estimated speeds must be compared with independent ground-truth measurements.

## 9. Implementation and Execution

### 9.1 Environment Setup

Clone or open the project directory and create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

Ensure the dashboard dependency is included in `requirements.txt`:

```text
streamlit
```

### 9.2 Run the Processing Pipeline

Run commands from the project root directory.

The main processing and validation commands are:

```powershell
python -m src.metric_calibration
python -m src.test_violation_logic
python -m src.continuous_speed_estimator
python -m src.detect_violations
python -m src.evaluate_final
python -m src.validate_outputs
python -m src.prepare_dashboard_data
python -m src.final_project_check
```

The video-processing command may take a considerable amount of time depending on the video length and available CPU resources.

If the generated outputs already exist and no processing code or calibration configuration has changed, the full video does not need to be processed again merely to open the dashboard.

### 9.3 Launch the Dashboard

Run:

```powershell
streamlit run dashboard/app.py
```

The dashboard can normally be accessed at:

`http://localhost:8501`

## 10. Dashboard Modules

The Streamlit dashboard provides five main sections.

### Overview

Displays the overall project statistics, including tracked vehicles, speed observations, average estimated speed, and maximum estimated speed.

### Speed Analysis

Presents the distribution of estimated speeds and compares speed observations across the two carriageways.

### Vehicle Records

Provides vehicle-level records with filters for carriageway, vehicle type, and average estimated speed. Filtered records can be exported as CSV.

### Violations

Displays qualifying overspeed events generated by the experimental event-detection logic.

### System Information

Describes the processing pipeline, calibration assumptions, technologies, and current system limitations.

## 11. Experimental Results

The final processing run was completed on the primary traffic video.

### 11.1 Processing Statistics

| Parameter | Result |
|---|---:|
| Frames processed | 7,594 |
| Processing time | 5,194.5 seconds |
| Average processing rate | 1.46 FPS |
| Unique tracking IDs | 743 |
| Valid tracks | 460 |
| Tracked detections | 26,919 |
| Valid speed observations | 776 |

### 11.2 Speed Estimation Results

| Metric | Experimental result |
|---|---:|
| Unique vehicles with speed observations | 455 |
| Mean estimated speed | 26.32 km/h |
| Median estimated speed | 25.49 km/h |
| Maximum estimated speed | 53.03 km/h |

These values describe the system's current experimental output. They do not establish the actual speeds of the vehicles.

### 11.3 Observation Quality

| Observation category | Vehicles |
|---|---:|
| Vehicles with repeated observations | 258 |
| Vehicles with one observation | 197 |
| Total vehicles | 455 |

Vehicles with only one observation provide limited temporal information. Repeated observations are more useful for examining the consistency of estimated speeds.

### 11.4 Overspeed Detection

The final run generated zero qualifying overspeed events at the configured 80 km/h threshold.

This result only describes the output of the current detection and event logic. It does not establish that no vehicle exceeded the speed limit.

### 11.5 Output Validation

The final automated project check passed.

The validation confirmed:

- All required project output files were present.
- Core CSV and JSON files could be loaded.
- Required data columns were available.
- No missing or non-numeric speed values were found.
- No negative speed estimates were found.
- No duplicate vehicle/timestamp records were found.
- Vehicle summary and tracking records were internally consistent.
- Calibration confidence remained marked as UNVERIFIED.

A successful software validation does not establish the physical accuracy of speed measurements.

## 12. Generated Output Files

The primary generated outputs are stored under:

`data/processed/`

| File | Description |
|---|---|
| `continuous_speed_final.mp4` | Processed video with detection, tracking, and speed information |
| `continuous_speed_final.csv` | Vehicle speed observations |
| `tracking_detections_final.csv` | Detection and tracking diagnostics |
| `track_lifecycle_final.csv` | Track lifecycle information |
| `violation_events_final.csv` | Qualifying overspeed event records |
| `vehicle_summary_all.csv` | Vehicle-level summary |
| `vehicle_summary_repeated.csv` | Vehicles with repeated speed observations |
| `dashboard_summary.json` | Summary data for the dashboard |

Calibration files are stored under:

`data/calibration/`

## 13. Current Limitations

1. Physical calibration is based on assumed road dimensions and has not been independently verified.
2. Speed accuracy has not been evaluated against ground-truth vehicle speeds.
3. Tracking IDs can fragment when vehicles are occluded or temporarily missed.
4. Some vehicles have only one speed observation.
5. The system has not been evaluated using a manually labelled detection test dataset.
6. Processing is relatively slow on the available CPU-only hardware.
7. Performance on night-time, foggy, rainy, moving-camera, and heavily obstructed footage has not been established.
8. The current overspeed results are experimental and are not suitable for legal enforcement.

## 14. Future Enhancements

- Verify physical calibration using measured road dimensions or surveyed reference points.
- Compare estimated speeds against independent ground-truth speed measurements.
- Improve vehicle tracking consistency and reduce ID fragmentation.
- Improve detection and tracking performance under occlusion.
- Evaluate performance on night-time and adverse-weather traffic videos.
- Optimize inference and video processing for low-resource hardware.
- Add more detailed vehicle trajectory analysis.
- Evaluate detection performance using manually labelled data.
- Extend dashboard visualizations and reporting features.

## 15. Conclusion

The project demonstrates an integrated computer vision pipeline for vehicle detection, tracking, experimental speed estimation, and overspeed event analysis using recorded traffic videos.

YOLO11n and ByteTrack are combined with road-region mapping and perspective transformation to generate vehicle-level observations. The generated results are organized into structured data files and presented through a Streamlit dashboard.

The completed implementation successfully processed the selected traffic video, generated speed observations, produced vehicle summaries, and passed the automated software validation checks.

The current system is an academic prototype. Further physical calibration, ground-truth evaluation, and performance testing are necessary before its speed estimates can be considered reliable for real-world traffic monitoring.

---

**Project:** Vehicle Speed Estimation System Using Computer Vision
**Category:** Academic AI/ML Project
**Status:** Implemented prototype with experimental speed estimation
**Calibration:** Assumption-based and unverified