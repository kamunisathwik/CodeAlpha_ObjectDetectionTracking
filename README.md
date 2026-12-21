# CodeAlpha Object Detection and Tracking

A real-time object detection and tracking project built with Python, OpenCV, and Ultralytics YOLO for the CodeAlpha Artificial Intelligence Internship.

## Features
- Live webcam detection or detection from a video file.
- Pre-trained YOLO model for object detection.
- Bounding boxes, class labels, and confidence scores.
- Persistent object tracking IDs using ByteTrack (default) or BoT-SORT.
- Adjustable confidence threshold.
- Optional saving of annotated video.
- Keyboard control: press `Q` or `Esc` to stop.

## Technology
- Python 3.10+
- Ultralytics YOLO
- OpenCV
- ByteTrack / BoT-SORT tracker
- Pytest

## Project structure
```text
CodeAlpha_ObjectDetectionTracking/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── tests/
    └── test_main.py
```

## Installation
Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

The first run downloads the selected pretrained YOLO weights (`yolo11n.pt`) automatically. An internet connection is required for this initial download. Keep the downloaded model file out of GitHub; it is ignored by `.gitignore`.

## Run with webcam
```bash
python main.py
```

Or explicitly choose webcam index 0:
```bash
python main.py --source 0
```

## Run with a video file
```bash
python main.py --source "videos/sample.mp4"
```

## Optional settings
```bash
python main.py --source 0 --confidence 0.45 --tracker botsort.yaml --save
```

- `--confidence`: detection confidence threshold from 0 to 1.
- `--tracker`: `bytetrack.yaml` or `botsort.yaml`.
- `--save`: saves annotated frames to `output/tracked_video.mp4`.

## Run tests
```bash
python -m pytest -q
```

## Notes and limitations
- The default `yolo11n.pt` model is a lightweight pretrained model suitable for a first local demo; performance depends on the laptop, camera, lighting, and video resolution.
- The first run may take longer while model weights are downloaded.
- Tracking IDs are estimates and can change after an object leaves the frame or is occluded.
- OpenCV's display window requires a desktop environment; this project is intended to run locally on a laptop, not in a headless server.
- Only use video footage you have permission to process.

## Internship task mapping
1. Open real-time input from a webcam or video file using OpenCV.
2. Run a pretrained YOLO model for object detection.
3. Process frames and draw bounding boxes with labels.
4. Track detected objects with ByteTrack or BoT-SORT.
5. Display labels and tracking IDs in the live output window.
