# =============================================================================
# YOLO Object Detector — Wrapper for YOLO11n
# =============================================================================

import torch
from dataclasses import dataclass
from ultralytics import YOLO


@dataclass
class Detection:
    """A single detected object in a frame."""
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    label: str                        # e.g. "person", "chair"
    confidence: float                 # 0.0 to 1.0
    center_x: int                     # horizontal center of bbox
    height: int                       # bbox height in pixels


class YOLODetector:
    """YOLO-based object detection and lane classification."""

    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 320,
                 confidence: float = 0.25, device: str = "auto"):
        self.imgsz = imgsz
        self.confidence = confidence

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = YOLO(weights)
        if self.device != "cpu":
            self.model.to(self.device)

        self.class_names = self.model.names

        print(f"[YOLODetector] Loaded {weights} on {self.device}")
        print(f"[YOLODetector] Classes: {len(self.class_names)} | "
              f"ImgSz: {self.imgsz} | Conf: {self.confidence}")

    def detect(self, frame) -> list[Detection]:
        """Run object detection on a single BGR frame."""
        results = self.model(
            frame,
            imgsz=self.imgsz,
            conf=self.confidence,
            verbose=False
        )

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.class_names[class_id]

                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    label=label,
                    confidence=conf,
                    center_x=(x1 + x2) // 2,
                    height=y2 - y1,
                ))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def classify_detections(self, detections: list[Detection],
                            frame_width: int, frame_height: int,
                            left_ratio: float = 0.33,
                            right_ratio: float = 0.66,
                            height_threshold: float = 0.40) -> dict:
        """
        Classify detections by lane ("left", "center", "right") and
        identify center-lane "blocking" obstacles.
        """
        left_bound = int(frame_width * left_ratio)
        right_bound = int(frame_width * right_ratio)

        classified = {
            "blocking": [],
            "left": [],
            "center": [],
            "right": [],
        }

        for det in detections:
            height_ratio = det.height / frame_height
            in_center = left_bound < det.center_x < right_bound

            if in_center and height_ratio > height_threshold:
                classified["blocking"].append(det)
            elif det.center_x <= left_bound:
                classified["left"].append(det)
            elif det.center_x >= right_bound:
                classified["right"].append(det)
            else:
                classified["center"].append(det)

        return classified
