# =============================================================================
# Depth Estimator — Monocular Depth from a Single RGB Camera
# =============================================================================
# Supports multiple depth estimation backends:
#   - Lite-Mono (tiny/small)  → Edge-friendly, lightweight
#   - MiDaS v3.1 Small        → Broader training, good quality
#   - Depth Anything V2 Small  → Best quality, heavier
#
# All backends output RELATIVE depth (not metric).
# "Relative" means: you can tell A is closer than B, but not that A is 2.3m.
#
# ADDING A NEW DEPTH MODEL:
#   1. Add a profile to DEPTH_PROFILES in utils/config.py
#   2. Add _load_<name>() and _infer_<name>() methods below
#   3. Register in _load_model() and _infer()
# =============================================================================

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class DepthResult:
    """Output of depth estimation."""
    # Relative depth map (H x W, float32)
    # Higher value = CLOSER to camera (inverse depth)
    # Normalized to 0.0-1.0 range
    depth_map: np.ndarray

    # Average depth in each lane (0.0-1.0, higher = closer)
    lane_depth: dict  # {"left": 0.3, "center": 0.7, "right": 0.2}

    # Clearance score for center region (0.0-1.0)
    # Lower = more open space ahead, Higher = something close ahead
    center_clearance: float


class DepthEstimator:
    """
    Monocular depth estimation from a single RGB camera.

    Usage:
        depth = DepthEstimator(profile=DEPTH_PROFILES["lite_mono_tiny"])
        result = depth.estimate(frame, left_bound=213, right_bound=427)
        print(result.center_clearance)  # 0.3 = lots of space
    """

    def __init__(self, profile: dict, device: str = "auto"):
        """
        Args:
            profile: A dict from DEPTH_PROFILES in config.py
            device: "auto", "cuda", or "cpu"
        """
        self.profile = profile
        self.architecture = profile["architecture"]
        self.input_h = profile["input_height"]
        self.input_w = profile["input_width"]

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.transform = None
        self._load_model()

        print(f"[DepthEstimator] Loaded {self.architecture} on {self.device}")

    def _load_model(self):
        """Load the appropriate depth model."""
        if self.architecture == "lite_mono":
            self._load_lite_mono()
        elif self.architecture == "midas":
            self._load_midas()
        elif self.architecture == "depth_anything_v2":
            self._load_depth_anything()
        else:
            raise ValueError(
                f"Unknown depth architecture: {self.architecture}. "
                f"Supported: lite_mono, midas, depth_anything_v2."
            )

    # =========================================================================
    # Lite-Mono
    # =========================================================================
    def _load_lite_mono(self):
        """
        Load Lite-Mono model.

        NOTE FOR IMPLEMENTER:
        1. Clone: git clone https://github.com/noahzn/Lite-Mono
        2. Download weights from their GitHub releases
        3. Place weights in models/weights/lite-mono-tiny.pth
        4. You'll need to add Lite-Mono's source to your Python path
           or copy the network definition files into models/architectures/
        """
        # TODO: Implement Lite-Mono loading
        # from models.architectures.lite_mono import LiteMono
        # self.model = LiteMono(model="lite-mono-tiny")
        # checkpoint = torch.load(weights_path, map_location=self.device)
        # self.model.load_state_dict(checkpoint["model"])
        # self.model.to(self.device).eval()

        raise NotImplementedError(
            "Lite-Mono loading is not yet implemented.\n"
            "To implement:\n"
            "  1. git clone https://github.com/noahzn/Lite-Mono\n"
            "  2. Download lite-mono-tiny weights from releases\n"
            "  3. Place in models/weights/lite-mono-tiny.pth\n"
            "  4. Fill in _load_lite_mono() and _infer_lite_mono()\n"
            "For quick testing, use 'midas' which loads via torch.hub (no local files)."
        )

    def _infer_lite_mono(self, frame: np.ndarray) -> np.ndarray:
        """Run Lite-Mono inference. Returns depth map (H x W, float32)."""
        raise NotImplementedError("Lite-Mono inference not yet implemented.")

    # =========================================================================
    # MiDaS v3.1 (loads via torch.hub — no local files needed)
    # =========================================================================
    def _load_midas(self):
        """
        Load MiDaS v3.1 Small via torch.hub.
        No local files needed — downloads automatically on first run.
        """
        print("[DepthEstimator] Downloading MiDaS v3.1 Small via torch.hub...")
        self.model = torch.hub.load(
            "intel-isl/MiDaS", "MiDaS_small", trust_repo=True
        )
        self.model.to(self.device).eval()

        # MiDaS transform
        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )
        self.transform = midas_transforms.small_transform

    def _infer_midas(self, frame: np.ndarray) -> np.ndarray:
        """Run MiDaS inference. Returns inverse depth map (H x W, float32)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)

        # Upsample to original size
        h, w = frame.shape[:2]
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.cpu().numpy()
        return depth

    # =========================================================================
    # Depth Anything V2
    # =========================================================================
    def _load_depth_anything(self):
        """
        Load Depth Anything V2 Small from HuggingFace.
        Requires: pip install transformers
        """
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError:
            raise ImportError(
                "Depth Anything V2 requires 'transformers' package.\n"
                "Install with: pip install transformers"
            )

        hf_id = self.profile.get("hf_model_id",
                                  "depth-anything/Depth-Anything-V2-Small-hf")
        print(f"[DepthEstimator] Downloading Depth Anything V2 from: {hf_id}")
        self.processor = AutoImageProcessor.from_pretrained(hf_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(hf_id)
        self.model.to(self.device).eval()

    def _infer_depth_anything(self, frame: np.ndarray) -> np.ndarray:
        """Run Depth Anything V2 inference."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        depth = outputs.predicted_depth  # (1, H, W)

        # Upsample to original size
        h, w = frame.shape[:2]
        depth = F.interpolate(
            depth.unsqueeze(1), size=(h, w),
            mode="bicubic", align_corners=False
        ).squeeze()

        return depth.cpu().numpy()

    # =========================================================================
    # Unified Interface
    # =========================================================================
    def _infer(self, frame: np.ndarray) -> np.ndarray:
        """Dispatch to correct inference method. Returns raw depth."""
        if self.architecture == "lite_mono":
            return self._infer_lite_mono(frame)
        elif self.architecture == "midas":
            return self._infer_midas(frame)
        elif self.architecture == "depth_anything_v2":
            return self._infer_depth_anything(frame)

    def _normalize_depth(self, raw_depth: np.ndarray) -> np.ndarray:
        """
        Normalize depth to 0.0-1.0 range where higher = closer.

        Most monocular depth models output inverse depth
        (higher value = closer), but the scale varies.
        This normalizes to a consistent range.
        """
        d_min = raw_depth.min()
        d_max = raw_depth.max()
        if d_max - d_min < 1e-6:
            return np.zeros_like(raw_depth, dtype=np.float32)
        normalized = (raw_depth - d_min) / (d_max - d_min)
        return normalized.astype(np.float32)

    def estimate(self, frame: np.ndarray,
                 left_bound: int = None,
                 right_bound: int = None) -> DepthResult:
        """
        Run depth estimation and compute lane analysis.

        Args:
            frame: BGR numpy array from cv2 (H, W, 3)
            left_bound: x-coordinate of left lane boundary
            right_bound: x-coordinate of right lane boundary

        Returns:
            DepthResult with normalized depth map and lane analysis
        """
        h, w = frame.shape[:2]

        if left_bound is None:
            left_bound = int(w * 0.33)
        if right_bound is None:
            right_bound = int(w * 0.66)

        # Run inference
        raw_depth = self._infer(frame)
        depth_map = self._normalize_depth(raw_depth)

        # Analyze bottom half (closer to robot, more relevant)
        bottom_half = depth_map[h // 2:, :]

        def lane_avg(region):
            if region.size == 0:
                return 0.0
            return float(np.mean(region))

        lane_depth = {
            "left": round(lane_avg(bottom_half[:, :left_bound]), 3),
            "center": round(lane_avg(bottom_half[:, left_bound:right_bound]), 3),
            "right": round(lane_avg(bottom_half[:, right_bound:]), 3),
        }

        # Center clearance: average depth in central forward region (30% to 90% height)
        # Higher value = something is close, Lower = open space
        center_roi = depth_map[int(h * 0.3):int(h * 0.9), left_bound:right_bound]
        center_clearance = round(lane_avg(center_roi), 3)

        return DepthResult(
            depth_map=depth_map,
            lane_depth=lane_depth,
            center_clearance=center_clearance,
        )

    def get_object_depth(self, depth_map: np.ndarray,
                         bbox: tuple[int, int, int, int]) -> float:
        """
        Get the median depth within a YOLO bounding box.
        Useful for knowing how close a detected object is.

        Args:
            depth_map: Normalized depth map from estimate()
            bbox: (x1, y1, x2, y2) from YOLODetector

        Returns:
            Median depth value (0.0-1.0, higher = closer)
        """
        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape[:2]

        # Clamp to valid range
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            return 0.0

        region = depth_map[y1:y2, x1:x2]
        return float(np.median(region))
