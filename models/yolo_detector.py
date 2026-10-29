# =============================================================================
# YOLO Object Detector — Wrapper for YOLO11n
# =============================================================================
# Wraps the Ultralytics YOLO model into a clean interface that returns
# structured Detection objects. Drop-in replacement for any YOLO variant
# (v8n, v9t, v10n, v11n — just change the weights file).
#
# Also works with non-YOLO alternatives if you subclass and override detect().
# =============================================================================

import torch
from dataclasses import dataclass
from ultralytics import YOLO


@dataclass
class Detection:
    """A single detected object in a frame."""
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    label: str                        # e.g. "person", "chair"
    class_id: int                     # COCO class index
    confidence: float                 # 0.0 to 1.0
    center_x: int                     # horizontal center of bbox
    center_y: int                     # vertical center of bbox
    width: int                        # bbox width in pixels
    height: int                       # bbox height in pixels


class YOLODetector:
    """
    YOLO-based object detection.

    Usage:
        detector = YOLODetector("yolo11n.pt")
        detections = detector.detect(frame)
        for det in detections:
            print(f"{det.label} at ({det.center_x}, {det.center_y})")
    """

    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 320,
                 confidence: float = 0.25, device: str = "auto"):
        """
        Args:
            weights: Path to YOLO weights file (.pt)
            imgsz: Inference resolution (smaller = faster, less accurate)
            confidence: Minimum confidence threshold for detections
            device: "auto", "cuda", "cpu", or "cuda:0"
        """
        self.imgsz = imgsz
        self.confidence = confidence

        # Resolve device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load model
        self.model = YOLO(weights)
        # Move to device (Ultralytics handles this internally too,
        # but being explicit helps with VRAM tracking)
        if self.device != "cpu":
            self.model.to(self.device)

        # Cache class names
        self.class_names = self.model.names

        print(f"[YOLODetector] Loaded {weights} on {self.device}")
        print(f"[YOLODetector] Classes: {len(self.class_names)} | "
              f"ImgSz: {self.imgsz} | Conf: {self.confidence}")

    def detect(self, frame) -> list[Detection]:
        """
        Run object detection on a single frame.

        Args:
            frame: BGR numpy array from cv2 (H, W, 3)

        Returns:
            List of Detection objects, sorted by confidence (highest first)
        """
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

                det = Detection(
                    bbox=(x1, y1, x2, y2),
                    label=label,
                    class_id=class_id,
                    confidence=conf,
                    center_x=(x1 + x2) // 2,
                    center_y=(y1 + y2) // 2,
                    width=x2 - x1,
                    height=y2 - y1,
                )
                detections.append(det)

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def classify_detections(self, detections: list[Detection],
                            frame_width: int, frame_height: int,
                            left_ratio: float = 0.33,
                            right_ratio: float = 0.66,
                            height_threshold: float = 0.40):
        """
        Classify each detection by lane and proximity.

        Returns a dict with:
            - "blocking": list of detections blocking the center lane
            - "left": detections in the left lane
            - "center": detections in the center lane (not blocking)
            - "right": detections in the right lane

        A detection is "blocking" if:
            1. Its center is in the center lane
            2. Its height is > height_threshold * frame_height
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
