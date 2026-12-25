from collections import Counter
from pathlib import Path
import sys
import tempfile

import cv2
import streamlit as st
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
MODEL_PATH = APP_DIR / "models" / "best.pt"

from utils.detector import FireSmokeDetector
from utils.video_utils import VideoDetector

st.set_page_config(
    page_title="Fire & Smoke Detection | Sohail Ahmed",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    .hero {
        padding: 1.7rem 2rem; border-radius: 18px; color: #f8fafc;
        background: linear-gradient(125deg, #111827 0%, #7f1d1d 58%, #ea580c 100%);
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: #fff; margin: 0 0 .35rem 0; font-size: 2.1rem; }
    .hero p { color: #ffedd5; margin: 0; }
    [data-testid="stMetric"] { border: 1px solid #e5e7eb; border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Inference settings")
    confidence = st.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Raise the threshold to hide lower-confidence detections.",
    )
    st.caption("Supported files: JPG, PNG, WEBP, MP4, AVI, MOV")
    st.divider()
    st.caption("Image and video inference runs on the machine hosting this Streamlit app.")

st.markdown(
    """
    <section class="hero">
      <h1>Fire &amp; Smoke Detection</h1>
      <p>Upload an image or video to inspect YOLO detections with an adjustable confidence threshold.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Research and portfolio demo only. Do not use this model as a fire alarm or as the basis for emergency decisions."
)

@st.cache_resource
def load_image_detector() -> FireSmokeDetector:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights are missing: {MODEL_PATH}")
    return FireSmokeDetector(str(MODEL_PATH))

@st.cache_resource
def load_video_detector() -> VideoDetector:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights are missing: {MODEL_PATH}")
    return VideoDetector(str(MODEL_PATH))

try:
    image_detector = load_image_detector()
    video_detector = load_video_detector()
except Exception as exc:
    st.error(f"The detection model could not be loaded: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image or video",
    type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov"],
    help="Files are written to a temporary location during inference and removed afterwards.",
)

if uploaded_file is None:
    st.info("Choose a file to start an inference run.")
else:
    file_ext = Path(uploaded_file.name).suffix.lower()

    if file_ext in {".jpg", ".jpeg", ".png", ".webp"}:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
                    temp_path = Path(temp_file.name)
                image.save(temp_path, format="JPEG", quality=95)
                annotated_bgr, results = image_detector.detect_image(
                    str(temp_path), conf=confidence
                )
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            boxes = results[0].boxes
            class_ids = boxes.cls.detach().cpu().tolist() if len(boxes) else []
            confidences = boxes.conf.detach().cpu().tolist() if len(boxes) else []
            names = image_detector.model.names
            detected_names = [
                names[int(class_id)] if isinstance(names, (list, tuple)) else names[int(class_id)]
                for class_id in class_ids
            ]

            left, right = st.columns(2, gap="large")
            with left:
                st.subheader("Uploaded image")
                st.image(image, use_container_width=True)
            with right:
                st.subheader("Annotated result")
                st.image(annotated_rgb, use_container_width=True)

            metric_cols = st.columns(3)
            metric_cols[0].metric("Detections", len(class_ids))
            metric_cols[1].metric(
                "Highest confidence",
                f"{max(confidences) * 100:.1f}%" if confidences else "—",
            )
            summary = Counter(detected_names)
            metric_cols[2].metric(
                "Detected classes",
                ", ".join(f"{name} ({count})" for name, count in summary.items())
                if summary else "None",
            )
        except Exception as exc:
            st.error(f"Image inference failed: {exc}")

    elif file_ext in {".mp4", ".avi", ".mov"}:
        st.subheader("Video inference")
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_path = Path(temp_file.name)
            with st.spinner("Processing video frames…"):
                frame_count = video_detector.detect_video(str(temp_path), conf=confidence)
            st.success(f"Processed {frame_count:,} video frames.")
        except Exception as exc:
            st.error(f"Video inference failed: {exc}")
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)