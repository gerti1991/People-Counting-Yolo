# Face recognition installation guide (Windows)

This document describes optional steps to enable the face recognition features. The core people-counting features do not require face recognition.

## Run the application

```bash
streamlit run main.py
```

## Prerequisites for face recognition

Face recognition depends on dlib and system build tools when installing from source.

Options (choose one):

1) Visual Studio Build Tools (recommended on Windows)
   - Install: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Select “C++ build tools” during installation
   - Then install Python packages:
     ```bash
     pip install dlib
     pip install face_recognition
     ```

2) Conda (if available)
   ```bash
   conda install -c conda-forge dlib
   conda install -c conda-forge face_recognition
   ```

3) Precompiled wheels
   - Download from: https://github.com/ageitgey/face_recognition/releases
   - Install the wheel matching your Python version

4) Alternative library (if dlib is blocked)
   ```bash
   pip install deepface
   ```

## Troubleshooting installation

- Verify CMake and a C++ compiler are available when building from source
- Ensure a recent pip: `python -m pip install --upgrade pip`
- If “cmake” Python package interferes, uninstall it and rely on system CMake

## Modes overview

- OpenCV fallback (no face_recognition): basic face detection
- With face_recognition: 128-d encodings and name matching

## Tips

- Good lighting and camera positioning improve recognition
- Registration with multiple angles improves accuracy
- The people-counting features work independently of face recognition
