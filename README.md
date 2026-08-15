# AI Exercise Form Analyzer

🚀 **Live Demo:** https://ai-exercise-form-analyzer.onrender.com/

A clean, modular, production-ready Flask and OpenCV application that automates video upload, validation, metadata extraction, and frame-by-frame storage.

This project is **Module 1** of the AI Exercise Form Analyzer pipeline, preparing standardized video frames for pose estimation, skeleton alignment, and exercise form analytics.

---

## 🚀 Live Deployment

The application is deployed on **Render** and can be accessed here:

👉 **Live Application:** https://ai-exercise-form-analyzer.onrender.com/

### Deployment Stack
- **GitHub** – Source code and version control
- **Render** – Cloud deployment
- **Python 3** – Runtime environment
- **Flask** – Web application framework
- **OpenCV** – Video processing
- **MediaPipe** – Pose estimation support

---

## 📌 Project Overview

This module acts as the ingestion engine for the exercise analysis pipeline. It accepts video submissions from users, enforces size/format boundaries, saves files safely, reads video metrics using OpenCV, and converts the video stream into a sequence of high-fidelity JPEG frames.

### Key Capabilities
- **Strict Video Validation**: Checks for unsupported formats, empty files, size violations (>50MB), duplicate filenames, and stream corruption.
- **Robust Metadata Parser**: Instantly extracts Resolution, FPS, Duration, and Frame Count.
- **High-Fidelity Frame Extractor**: Converts videos into zero-padded sequential images (`frame_000001.jpg`).
- **Clean Architecture & SOLID Design**: Fully separated layers for routes, services, utilities, and validation.
- **Premium Dark Glassmorphic UI**: Beautiful frontend with drag-and-drop feedback, progress loaders, and sampled frame previews.

---

## 📁 Folder Structure

```
AI_Exercise_Form_Analyzer/
├── app.py                   # Flask server startup and route controllers
├── config.py                # Environment configurations, limits, and directory definitions
├── requirements.txt         # Project dependencies
├── README.md                # General documentation
├── .gitignore               # Exclusions for python caching, logs, uploads, and frames
├── uploads/                 # Storage for safely processed source video files
├── frames/                  # Destination folder for extracted sequential frames
├── logs/                    # Folder containing detailed rotation logs
├── static/
│   └── style.css            # Custom CSS for dark glassmorphic interface
├── templates/
│   ├── index.html           # Professional upload dashboard template
│   └── result.html          # Processing summary, metrics, and frame preview page
├── utils/
│   ├── __init__.py          # Utilities package init
│   ├── helpers.py           # Logging and directory management helpers
│   ├── validator.py         # Extensible custom exception-driven video validator
│   ├── video_handler.py     # OpenCV metadata analyzer
│   └── frame_extractor.py   # High-efficiency frame-by-frame file writer
├── services/
│   ├── __init__.py          # Services package init
│   └── video_service.py     # Orchestration service containing transaction logic
└── tests/
    ├── __init__.py          # Test suite package init
    ├── test_routes.py       # Flask endpoint integration tests
    └── test_validator.py    # Unit tests for video validator constraints
```

---

## 🛠️ Installation

Ensure you have **Python 3.8+** installed.

1. **Clone or Navigate to the Workspace Directory**:
   ```bash
   cd AI_Exercise_Form_Analyzer
   ```

2. **Create and Activate a Virtual Environment (Recommended)**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows, use: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📚 Libraries & Dependencies

All dependencies are defined in `requirements.txt`:
- **Flask**: WSGI web application framework.
- **Werkzeug**: Standard routing and upload file security utils.
- **opencv-python-headless**: Headless OpenCV bindings for server-side video manipulation and decoders.
- **numpy**: Numerical processing support.
- **pytest**: Test execution suite.

---

## 🚀 How to Run

### Starting the Flask Application
Run the Flask development server:
```bash
python3 app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/` to use the upload portal.

### Running the Test Suite
Execute the unit and integration tests using pytest:
```bash
python3 -m pytest tests/
```

---

## 🔄 Working Flow

```mermaid
graph TD
    A[User Selects Video File] --> B[Frontend Checks Extension]
    B -->|Passed| C[User Submits Form]
    C -->|Trigger Processing Overlay| D[Server Pre-Validates Filename & Format]
    D -->|Passed| E[Server Saves Video to uploads/]
    E --> F[Server Post-Validates File Size & Integrity]
    F -->|Passed| G[VideoHandler Reads Video Info]
    G --> H[FrameExtractor Cleans frames/ & Extracts JPGs]
    H --> I[Service Saves Metadata to Session]
    I --> J[User Redirected to GET /result]
    J --> K[Sampled Frame Previews Rendered]
```

---

## 📦 Expected Output

### Extracted Video Storage
- **Source Videos**: Kept at `uploads/` (e.g. `uploads/squats.mp4`).
- **Extracted Frames**: Kept at `frames/` (e.g., `frames/frame_000001.jpg`, `frames/frame_000002.jpg`, ..., `frames/frame_000090.jpg`).
- **Detailed System Logs**: Appended to `logs/video_processing.log`.

---

## 🤝 Developer Handover Protocol (Member 2: Pose Estimation)

This Video Processing Module is designed to easily plug into **Member 2's Pose Estimation** codebase. 

### How to consume the frames:
Member 2 can load the standardized extracted frames from the folder directory defined by `Config.FRAMES_FOLDER` (`/home/ubuntu/RM/frames`).

Use this boilerplate python code to loop through and analyze the frames sequentially:

```python
import glob
import cv2
from pathlib import Path

# 1. Define location of extracted frames
FRAMES_DIR = Path("/home/ubuntu/RM/frames")

# 2. Get sorted list of extracted frame paths
frame_paths = sorted(list(FRAMES_DIR.glob("frame_*.jpg")))

print(f"Loaded {len(frame_paths)} frames for processing.")

# 3. Stream frames into your Pose Estimator
for path in frame_paths:
    # Read the image frame
    frame = cv2.imread(str(path))
    
    # -------------------------------------------------------------
    # TODO (Member 2): Run Pose Estimation / Skeleton Detection
    # Example using MediaPipe Pose:
    # image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # results = pose.process(image_rgb)
    # -------------------------------------------------------------
    
    # Process skeleton coordinate results...
```

---

## 🔮 Future Scope (AI Exercise Form Analyzer)
Once Module 1 is deployed:
1. **Module 2 (Pose Estimation)**: Process the sequential frames to identify skeleton joints and compute coordinates.
2. **Module 3 (Exercise recognition & Joint Angle Calculation)**: Calculate angles between bones (e.g., knee flexion angle during squat).
3. **Module 4 (Rep Counting & Analytics)**: Detect state changes to count repetitions and compute velocities/durations.
4. **Module 5 (Feedback Generation & UI)**: Overlay joint wireframes onto the video, chart metrics, and export form feedback reports.
