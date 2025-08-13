# People Counting System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLO](https://img.shields.io/badge/YOLO-v9-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Version](https://img.shields.io/badge/Version-2.1.0-brightgreen.svg)

A clean, documented people-counting application using YOLOv9 and Streamlit.

---

## Features

- Real-time camera counting with unique-person tracking
- Video file processing with summary statistics
- Custom counting areas (zone-based counting)
- Optional face recognition with local processing and fallback
- Universal camera support via environment configuration (USB, IP, RTSP)

---

## Quick start

Install dependencies:
```bash
pip install -r requirements.txt
```

Optional extras (face recognition, viz):
```bash
pip install -r optional-requirements.txt
```

Run the app:
```bash
streamlit run app.py
```

Open http://localhost:8501 and select the desired mode.

---

## Results

Video processing outputs:
- Unique people count
- Peak occupancy (max in frame)
- Average people per frame
- Annotated output video

Live camera features:
- Unique tracking in real time
- Coordinate-based custom areas and presets
- FPS and counts displayed in the UI
- Screenshot capture to the results/ folder

---

## Requirements

- Python 3.8+
- Camera device or stream (for live mode)
- Internet access for first-time model download

Platforms: Windows 10/11, macOS 10.15+, Ubuntu 20.04+

---

## Project structure

```
People-Counting-Yolo-MyVersion/
├── app.py                      # Streamlit application
├── camera.py                   # Live camera logic and ROI
├── face_recognition_system.py  # Optional face recognition
├── integrated_tracking.py      # YOLO + face recognition
├── models/
│   └── model.py                # YOLO model and video processing
├── quick_test.py               # Quick environment check
├── system_test.py              # System checks
├── tests/                      # Test suite
├── requirements.txt            # Dependencies
├── .env.example                # Configuration template
├── data/                       # Input and face database
├── results/                    # Output videos and screenshots
└── yolov9c.pt                  # Model (auto-downloaded if missing)
```

---

## Custom counting areas

In Live Camera mode:
1. Enable “Custom Counting Area”
2. Enable “Area Setup Mode”
3. Set coordinates (X1,Y1 top-left, X2,Y2 bottom-right) or use presets
4. Start camera; only in-area detections are counted

The overlay displays in-area (green) and outside (red) detections.

---

## Configuration

Create a `.env` from `.env.example` and set camera sources and defaults. Examples:
```env
USB_CAMERA_0=0
IP_CAMERA_1=http://192.168.1.100:8080/video
RTSP_CAMERA_1=rtsp://user:pass@192.168.1.200:554/stream1

CAMERA_WIDTH=640
CAMERA_HEIGHT=480
CAMERA_FPS=30
DEFAULT_CONFIDENCE=0.5
DEFAULT_TRACKING_DISTANCE=80
CAMERA_TIMEOUT=10
FRAME_BUFFER_SIZE=1
```

More camera setup details: see `docs/CAMERA_SETUP_GUIDE.md`.

---

## Face recognition (optional)

Install extras:
```bash
pip install -r optional-requirements.txt
```

Features:
- Multi-angle registration
- Live recognition with confidence
- Local-only processing and OpenCV fallback

See `docs/FACE_RECOGNITION_GUIDE.md` for details. For Windows install help see `docs/INSTALLATION_HELP.md`.

---

## Testing

Quick check:
```bash
python quick_test.py
```

System test:
```bash
python tests/test_system.py
```

---

## License

MIT License. See `LICENSE`.

Third-party components: YOLOv9 (Ultralytics), OpenCV, Streamlit, PyTorch.

---

## Notes

- Model path can be customized via environment variable `YOLO_MODEL_PATH` (defaults to `yolov9c.pt`).
- For CPU-only systems, Ultralytics/PyTorch will fall back to CPU automatically.
