# Human Tracking

Python-based human detection and human-following experiments using:

- YOLOv8 for person detection
- Intel RealSense for RGB-D input
- Deep SORT for multi-object tracking
- OpenCV for visualization and control feedback

## Files

- `human_detect.py` - Detects people and selects the nearest person.
- `human_follow_tracking.py` - Tracks and follows a selected target using Deep SORT and color re-identification.
- `human_follow_PID.py` - PID-based follow logic for smoother target alignment.
- `test_camera.py` - Camera test script.

## Requirements

- Python 3.10+
- Intel RealSense camera
- RealSense SDK / Python bindings

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model

This project uses `yolov8n.pt`. If you prefer not to store model weights in GitHub, remove the file from the repo and let Ultralytics download it when needed.

## Run

```bash
python human_detect.py
python human_follow_tracking.py
python human_follow_PID.py
```
