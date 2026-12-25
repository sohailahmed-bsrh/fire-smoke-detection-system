import cv2
import streamlit as st
from ultralytics import YOLO


class VideoDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect_video(self, input_video: str, conf: float = 0.25) -> int:
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise ValueError("The uploaded video could not be opened.")

        frame_placeholder = st.empty()
        frame_count = 0
        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                results = self.model.track(
                    frame,
                    conf=conf,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
                annotated_frame = cv2.cvtColor(
                    results[0].plot(), cv2.COLOR_BGR2RGB
                )
                frame_count += 1
                frame_placeholder.image(
                    annotated_frame,
                    channels="RGB",
                    use_container_width=True,
                    caption=f"Processed frame {frame_count}",
                )
        finally:
            cap.release()

        if frame_count == 0:
            raise ValueError("No readable frames were found in the uploaded video.")
        return frame_count