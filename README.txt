AI HUMAN DETECTION SYSTEM — COMPLETE SOURCE CODE

FILES
- app.py: complete Streamlit application source code
- requirements.txt: required packages for image detection, webcam capture and live streaming
- run_windows.bat: Windows launch helper

RECOMMENDED ENVIRONMENT
- Windows 10/11
- Python 3.11 or 3.12 (recommended for compatibility with AI/video packages)
- Laptop built-in webcam or USB webcam
- Internet access on first run so Ultralytics can download yolov8n.pt

SETUP
1. Extract this folder to a normal writable folder, e.g. D:\AI_Human_Detection.
2. Open Command Prompt or PowerShell in that folder.
3. Create a virtual environment:
   py -3.12 -m venv .venv
4. Activate it in PowerShell:
   .\.venv\Scripts\Activate.ps1
   (If using Command Prompt: .venv\Scripts\activate.bat)
5. Upgrade pip and install packages:
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
6. Start the application:
   python -m streamlit run app.py
7. Open the local URL shown in the terminal, normally http://localhost:8501.

FEATURES
- Image upload (JPG, JPEG, PNG, WEBP)
- Webcam photo capture and image detection
- Optional continuous browser webcam detection through streamlit-webrtc
- YOLOv8 object detection, bounding boxes and confidence scores
- Human/animal/other object counts
- Annotated image download
- Optional approximate age estimate if DeepFace is separately installed
- CSV detection history and CSV download

IMPORTANT
- The first run downloads the YOLOv8n model file and may take time.
- Allow webcam permission in the browser for camera features.
- If streamlit-webrtc or av fails to install under Python 3.14, use Python 3.11 or 3.12.
- If you do not need continuous live video, the image upload and captured-photo modes can still be used without the optional live-stream packages.
- The five dashboard pictures generated for the report are illustrative mockups, not real screenshots or actual performance measurements.
- Detection results depend on image quality, lighting, occlusion and the model.
