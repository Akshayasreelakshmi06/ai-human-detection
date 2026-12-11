
import streamlit as st
import numpy as np
import cv2
import csv
import io
import threading
from datetime import datetime
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

try:
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
    WEBRTC_AVAILABLE = True
except Exception:
    av = None
    webrtc_streamer = None
    VideoProcessorBase = object
    WEBRTC_AVAILABLE = False

# Optional age-estimation module
try:
    from deepface import DeepFace
    AGE_AVAILABLE = True
except Exception:
    DeepFace = None
    AGE_AVAILABLE = False

# --------------------------------------------------
# Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="AI Human Detection System",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = BASE_DIR / "snapshots"
LOG_DIR = BASE_DIR / "detection_logs"
LOG_FILE = LOG_DIR / "website_detections.csv"

SNAPSHOT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

MODEL_NAME = "yolov8n.pt"

# Common animal categories included in the standard COCO model
ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe"
}

# --------------------------------------------------
# Professional UI styling
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #edf2ff;
}
[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #25314b;
}
.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}
.hero {
    background: linear-gradient(120deg, #14213d, #162d4d);
    border: 1px solid #2b4668;
    border-radius: 18px;
    padding: 26px 30px;
    margin-bottom: 22px;
}
.eyebrow {
    color: #63e6be;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}
.hero h1 {
    color: #f5f8ff;
    font-size: 32px;
    margin: 8px 0;
}
.hero p {
    color: #b8c7df;
    margin-bottom: 0;
}
.metric-card {
    background: #131d31;
    border: 1px solid #263650;
    padding: 18px;
    border-radius: 14px;
    min-height: 112px;
}
.metric-label {
    color: #9cacc7;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.metric-value {
    color: #f5f8ff;
    font-size: 29px;
    font-weight: 700;
    margin-top: 8px;
}
.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #edf2ff;
    margin: 12px 0;
}
div.stButton > button {
    border-radius: 10px;
    min-height: 42px;
    font-weight: 600;
}
div[data-testid="stFileUploader"] {
    background: #131d31;
    border-radius: 12px;
}
.small-note {
    color: #9cacc7;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# Load detector only once
# --------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_NAME)


class LiveDetectionProcessor(VideoProcessorBase):
    """Run YOLO on each frame received from the browser webcam."""
    def __init__(self):
        self.model = load_model()
        self.confidence = 0.25
        self.lock = threading.Lock()
        self.people = 0
        self.animals = 0
        self.other = 0
        self.total = 0
        self.last_error = None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        try:
            result = self.model.predict(
                source=image,
                conf=float(self.confidence),
                imgsz=640,
                max_det=100,
                verbose=False
            )[0]
            annotated = result.plot()

            people = animals = other = 0
            if result.boxes is not None:
                for class_id in result.boxes.cls.cpu().tolist():
                    label = str(self.model.names[int(class_id)]).lower()
                    if label == "person":
                        people += 1
                    elif label in ANIMAL_CLASSES:
                        animals += 1
                    else:
                        other += 1

            with self.lock:
                self.people = people
                self.animals = animals
                self.other = other
                self.total = people + animals + other
                self.last_error = None

            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception as error:
            with self.lock:
                self.last_error = str(error)
            return frame

    def get_stats(self):
        with self.lock:
            return {
                "people": self.people,
                "animals": self.animals,
                "other": self.other,
                "total": self.total,
                "error": self.last_error
            }


# --------------------------------------------------
# Detection and age-estimation functions
# --------------------------------------------------
def estimate_age(face_image):
    """Return a rough age estimate if DeepFace is available."""
    if not AGE_AVAILABLE:
        return None

    try:
        result = DeepFace.analyze(
            img_path=face_image,
            actions=["age"],
            detector_backend="opencv",
            enforce_detection=True,
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        return int(round(float(result["age"])))
    except Exception:
        return None


def analyse_image(image, model, confidence, estimate_human_age):
    rgb = np.array(image.convert("RGB"))
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    results = model.predict(
        frame,
        conf=confidence,
        imgsz=640,
        max_det=100,
        verbose=False
    )

    result = results[0]
    records = []
    annotated = frame.copy()

    if result.boxes is None:
        return Image.fromarray(rgb), records

    for box in result.boxes:
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].cpu().tolist()
        )
        score = float(box.conf[0].cpu())
        class_id = int(box.cls[0].cpu())
        label = model.names[class_id]

        x1 = max(0, min(x1, frame.shape[1] - 1))
        x2 = max(0, min(x2, frame.shape[1] - 1))
        y1 = max(0, min(y1, frame.shape[0] - 1))
        y2 = max(0, min(y2, frame.shape[0] - 1))

        is_person = label.lower() == "person"
        is_animal = label.lower() in ANIMAL_CLASSES

        # Different colors for people, animals and other objects
        color = (
            (40, 220, 150) if is_person else
            (255, 190, 70) if is_animal else
            (220, 130, 255)
        )

        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), color, 2
        )

        display_label = f"{label.upper()} {score:.0%}"
        cv2.rectangle(
            annotated, (x1, max(0, y1 - 28)),
            (min(frame.shape[1] - 1, x1 + 245), y1),
            color, -1
        )
        cv2.putText(
            annotated, display_label,
            (x1 + 5, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (15, 22, 35), 1, cv2.LINE_AA
        )

        age = None

        # Age estimation is attempted only for detected people.
        # Face detection is performed on the crop, not the whole frame.
        if is_person and estimate_human_age and AGE_AVAILABLE:
            crop = frame[y1:y2, x1:x2]

            if crop.size:
                age = estimate_age(crop)

        records.append({
            "Object": label,
            "Category": (
                "Human" if is_person else
                "Animal" if is_animal else
                "Other object"
            ),
            "Confidence": round(score * 100, 1),
            "Approx. age (years)": age if is_person else None,
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2
        })

    annotated_rgb = cv2.cvtColor(
        annotated, cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(annotated_rgb), records


def save_history(records, source):
    """Append detections to CSV using Python's built-in csv module."""
    if not records:
        return

    fieldnames = [
        "Timestamp",
        "Source",
        "Object",
        "Category",
        "Confidence",
        "Approx. age (years)"
    ]
    timestamp = datetime.now().isoformat(timespec="seconds")
    file_exists_and_has_data = LOG_FILE.exists() and LOG_FILE.stat().st_size > 0

    with LOG_FILE.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists_and_has_data:
            writer.writeheader()

        for record in records:
            writer.writerow({
                "Timestamp": timestamp,
                "Source": source,
                "Object": record["Object"],
                "Category": record["Category"],
                "Confidence": record["Confidence"],
                "Approx. age (years)": record["Approx. age (years)"]
            })


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🔎 AI HUMAN DETECTION")
    st.caption("AI-Powered Computer Vision")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Live Webcam", "Detection Studio", "Detection History", "About Project"]
    )

    st.divider()
    st.markdown("### Model Settings")

    confidence = st.slider(
        "Detection confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05
    )

    enable_age = st.checkbox(
        "Enable approximate human age",
        value=True
    )

    st.caption(
        "Age estimation requires the optional DeepFace package "
        "and a visible face."
    )

    st.divider()
    st.caption("YOLO • OpenCV • Streamlit")


# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">COMPUTER VISION / LIVE ANALYSIS</div>
  <h1>AI Human Detection System</h1>
  <p>Detect people in uploaded images, webcam captures, and live webcam video.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Detection studio
# --------------------------------------------------
if page == "Live Webcam":
    st.markdown("### Live Webcam Detection")
    st.write(
        "Start the webcam to analyse video frames continuously. "
        "Allow camera access if your browser asks."
    )

    if not WEBRTC_AVAILABLE:
        st.error("Live webcam support is not installed.")
        st.code("python -m pip install streamlit-webrtc av")
        st.info(
            "Install the packages in your active .venv, then restart Streamlit. "
            "If installation fails on Python 3.14, use Python 3.11 or 3.12."
        )
    else:
        st.caption(
            "Click START in the video panel. Live detection runs while the "
            "camera is active."
        )
        ctx = webrtc_streamer(
            key="ai-human-creature-live",
            video_processor_factory=LiveDetectionProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )

        if ctx.video_processor:
            ctx.video_processor.confidence = confidence
            stats = ctx.video_processor.get_stats()

            st.markdown("#### Live Detection Statistics")
            a, b, c, d = st.columns(4)
            with a:
                metric_card("Objects detected", stats["total"])
            with b:
                metric_card("People", stats["people"])
            with c:
                metric_card("Animals", stats["animals"])
            with d:
                metric_card("Other objects", stats["other"])

            if stats["error"]:
                st.error(f"Live detector error: {stats['error']}")

        st.warning(
            "Live mode estimates objects only. Approximate age estimation "
            "remains available in Detection Studio for captured images."
        )


elif page == "Detection Studio":

    col_source, col_settings = st.columns([1.4, 1])

    with col_source:
        st.markdown("### 01 / Input Source")
        source_mode = st.radio(
            "Choose input",
            ["Capture from webcam", "Upload image"],
            horizontal=True
        )

    image = None

    if source_mode == "Capture from webcam":
        st.caption("Step 1: Click **Take Photo** under the camera preview. Detection starts after the photo is captured.")
        camera_capture = st.camera_input(
            "Laptop webcam preview — click Take Photo to capture"
        )
        if camera_capture is not None:
            try:
                image = Image.open(camera_capture).convert("RGB")
                st.success("Photo captured. The AI detector will analyse this frame below.")
            except Exception as camera_error:
                st.error(f"Could not read the captured photo: {camera_error}")

    else:
        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")

    if image is not None:
        st.markdown("### 02 / Detection Results")

        try:
            with st.spinner("Loading AI model and analysing image..."):
                model = load_model()
                annotated, records = analyse_image(
                    image, model, confidence, enable_age
                )

            total = len(records)
            people = sum(r["Category"] == "Human" for r in records)
            animals = sum(r["Category"] == "Animal" for r in records)
            other = total - people - animals

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                metric_card("Objects detected", total)
            with c2:
                metric_card("People", people)
            with c3:
                metric_card("Animals", animals)
            with c4:
                metric_card("Other objects", other)

            left, right = st.columns([1.5, 1])

            with left:
                st.markdown("#### Annotated Image")
                st.image(
                    annotated,
                    use_container_width=True
                )

                # Provide a downloadable annotated image
                buffer = io.BytesIO()
                annotated.save(buffer, format="JPEG")

                st.download_button(
                    "Download detection result",
                    data=buffer.getvalue(),
                    file_name="ai_detection_result.jpg",
                    mime="image/jpeg",
                    key="download_result"
                )

            with right:
                st.markdown("#### Detection Details")

                if records:
                    display_records = [
                        {
                            "Object": record["Object"],
                            "Category": record["Category"],
                            "Confidence": record["Confidence"],
                            "Approx. age (years)": record["Approx. age (years)"]
                        }
                        for record in records
                    ]
                    st.dataframe(
                        display_records,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No objects detected. Try a clearer image or lower confidence.")

                if enable_age and not AGE_AVAILABLE:
                    st.warning(
                        "Age estimation is not installed. Object detection "
                        "works, but age values are unavailable."
                    )

                st.caption(
                    "Human age estimates are approximate, not verified ages."
                )

            if st.button("Save results to detection history"):
                save_history(records, source_mode)
                st.success("Detection results saved.")

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.info(
                "Check your model installation and try another image."
            )

    else:
        if source_mode == "Capture from webcam":
            st.info("No photo has been captured yet. Click **Take Photo** below the webcam preview. The live preview alone is not sent to the AI detector.")
        else:
            st.info("Choose an image file above. The AI detector will analyse it after it is uploaded.")


# --------------------------------------------------
# Detection history
# --------------------------------------------------
elif page == "Detection History":
    st.markdown("### Detection History")

    if LOG_FILE.exists():
        try:
            with LOG_FILE.open("r", newline="", encoding="utf-8") as csv_file:
                history = list(csv.DictReader(csv_file))

            if history:
                st.dataframe(
                    history,
                    use_container_width=True,
                    hide_index=True
                )

                csv_buffer = io.StringIO()
                fieldnames = list(history[0].keys())
                writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(history)

                st.download_button(
                    "Download CSV history",
                    data=csv_buffer.getvalue().encode("utf-8"),
                    file_name="detection_history.csv",
                    mime="text/csv"
                )
            else:
                st.info("No saved detection records yet.")

        except Exception as error:
            st.error(f"Could not read history: {error}")
    else:
        st.info("Save a detection result to create history.")


# --------------------------------------------------
# About
# --------------------------------------------------
elif page == "About Project":
    st.markdown("### About the System")

    st.write(
        "AI Human Detection System is a laptop-based computer-vision project "
        "that uses a pretrained YOLO model to locate people in images and webcam frames."
    )

    st.markdown("""
    **Technology stack**
    - Python
    - Streamlit web interface
    - Ultralytics YOLO
    - OpenCV image processing
    - Optional DeepFace age estimation
    - CSV detection history

    **Limitations**
    - Standard YOLO models detect only their trained object categories.
    - The standard YOLO model can detect other trained object classes in addition to people.
    - Age estimation can be inaccurate and should not be treated as fact.
    - Live webcam streaming requires streamlit-webrtc and av to be installed and camera permission to be granted.
    - Age estimates are optional, approximate, and should not be treated as verified personal information.
    """)
