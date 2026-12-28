"""
YOLO object detection for Meta Habitat Visual Navigation.
"""

import cv2
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"


def load_detector():
    """Load the pretrained YOLO model once."""
    print("Loading YOLO model:", MODEL_NAME)
    return YOLO(MODEL_NAME)


def detect_objects(rgb_image, model, confidence=0.25):
    """Detect objects and return bounding box coordinates."""

    image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        verbose=False
    )

    result = results[0]
    annotated_image = result.plot()

    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())

            detections.append({
                "label": model.names[class_id],
                "confidence": score,
                "bbox": [x1, y1, x2, y2]
            })

    return detections, annotated_image
