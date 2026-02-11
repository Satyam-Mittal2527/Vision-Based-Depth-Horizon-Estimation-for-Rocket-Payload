# 🚀 Vision-Based Attitude & Depth Estimation System

## 📌 Project Description

This repository contains two computer vision models developed for
real-time onboard experimentation:

1.  **Horizon-Based Attitude Estimation (Roll Detection)**
2.  **Depth-Pro Monocular Depth Estimation**

The system is designed for lightweight embedded vision applications such
as UAVs, sounding rockets, and autonomous platforms.

⚠️ **Note:** Both models are currently validated on recorded video and
webcam feeds.\
They are yet to be tested under real-time rocket launch dynamics and
high-vibration flight environments.

------------------------------------------------------------------------

# 1️⃣ Horizon Detection Model

## 🔍 Overview

This model detects the horizon line from a forward-facing camera feed
and estimates the roll angle.

### Features

-   Sky-ground segmentation using color-based thresholding
-   Centroid-based horizon estimation
-   Real-time roll angle computation
-   Lightweight (No deep learning required)
-   Suitable for embedded systems (e.g., Raspberry Pi)

------------------------------------------------------------------------

## 🛠 Requirements

``` bash
pip install opencv-python numpy
```

------------------------------------------------------------------------

## ▶️ Run with Webcam

``` bash
python horizon_camera_final.py
```

Press **Q** to exit.

------------------------------------------------------------------------

## ▶️ Run with Video File

Place your test video inside the project folder and rename it:

    horizon_video.mp4

Then run:

``` bash
python horizon_video_real_time.py
```

The script automatically synchronizes playback using the original video
FPS.

------------------------------------------------------------------------

# 2️⃣ Depth-Pro Model (Monocular Depth Estimation)

## 🔍 Overview

This model estimates scene depth from a single RGB frame using the
Depth-Pro neural network.

### Features

-   Real-time webcam capture
-   Depth prediction in meters
-   Heatmap overlay visualization
-   Center-region distance estimation
-   GPU acceleration (optional)

------------------------------------------------------------------------

## 🛠 Requirements

``` bash
pip install torch torchvision opencv-python numpy depth-pro
```

For GPU acceleration: - Ensure CUDA is installed properly - Compatible
NVIDIA GPU required

------------------------------------------------------------------------

## ▶️ Run Depth-Pro (Webcam)

``` bash
python depth_estimation.py
```

Press **Q** to exit.

------------------------------------------------------------------------

# 📂 Recommended Folder Structure

    project_folder/
    │
    ├── Depth
    ├── depth_estimation.py
    ├── Horizon
    ├── horizon_video_real_time.mp4
    ├── README.md

------------------------------------------------------------------------

# 🎯 Potential Applications

-   UAV attitude stabilization
-   Vision-based navigation
-   Terrain awareness systems
-   Obstacle detection
-   Embedded onboard autonomy systems
-   Experimental rocket payload vision systems

------------------------------------------------------------------------

# ⚠️ Experimental Status

Both models have been validated in controlled environments using: -
Webcam feeds - Recorded video data

They have **not yet been tested in real-time rocket launch conditions**,
including:

-   High acceleration
-   Vibrational loading
-   Rapid altitude change
-   Extreme lighting variation

Future validation under flight conditions is planned.

------------------------------------------------------------------------

# 👨‍💻 Development Purpose

Developed as part of experimental onboard vision research for autonomous
aerospace systems and real-time embedded computer vision
experimentation.
