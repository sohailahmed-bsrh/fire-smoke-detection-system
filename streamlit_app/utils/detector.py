from ultralytics import YOLO
import cv2


class FireSmokeDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_image(self, image_path, conf=0.5):
        results = self.model.predict(
            source=image_path,
            conf=conf,
            save=False
        )

        annotated_image = results[0].plot()
        return annotated_image, results

    def detect_frame(self, frame, conf=0.5):
        results = self.model.predict(
            source=frame,
            conf=conf,
            save=False,
            verbose=False
        )

        annotated_frame = results[0].plot()
        return annotated_frame, results