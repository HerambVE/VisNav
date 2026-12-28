# =============================================================================
# Depth Estimator — Monocular Depth from a Single RGB Camera
# =============================================================================
# Supports:
#   - MiDaS v3.1 Small (via torch.hub)
#   - Depth Anything V2 Small (via HuggingFace transformers)
#
# Outputs normalized relative inverse depth (0.0-1.0, higher = closer).
# =============================================================================

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class DepthResult:
    """Output of depth estimation."""
    depth_map: np.ndarray       # Normalized inverse depth (H x W, float32, 0.0-1.0)
    lane_depth: dict            # {"left": 0.3, "center": 0.7, "right": 0.2}
    center_clearance: float     # Average depth in center forward ROI (higher = closer)


class DepthEstimator:
    """Monocular depth estimation from a single RGB camera."""

    def __init__(self, profile: dict, device: str = "auto"):
        self.profile = profile
        self.architecture = profile["architecture"]

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.transform = None
        self.processor = None
        self._load_model()

        print(f"[DepthEstimator] Loaded {self.architecture} on {self.device}")

    def _load_model(self):
        """Load the appropriate depth model."""
        if self.architecture == "midas":
            self._load_midas()
        elif self.architecture == "depth_anything_v2":
            self._load_depth_anything()
        else:
            raise ValueError(
                f"Unknown depth architecture: {self.architecture}. "
                f"Supported: midas, depth_anything_v2."
            )

    def _load_midas(self):
        """Load MiDaS v3.1 Small via torch.hub."""
        print("[DepthEstimator] Downloading MiDaS v3.1 Small via torch.hub...")
        self.model = torch.hub.load(
            "intel-isl/MiDaS", "MiDaS_small", trust_repo=True
        )
        self.model.to(self.device).eval()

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

        h, w = frame.shape[:2]
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        return prediction.cpu().numpy()

    def _load_depth_anything(self):
        """Load Depth Anything V2 Small from HuggingFace."""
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

        depth = outputs.predicted_depth
        h, w = frame.shape[:2]
        depth = F.interpolate(
            depth.unsqueeze(1), size=(h, w),
            mode="bicubic", align_corners=False
        ).squeeze()

        return depth.cpu().numpy()

    def _infer(self, frame: np.ndarray) -> np.ndarray:
        """Dispatch to correct inference method."""
        if self.architecture == "midas":
            return self._infer_midas(frame)
        elif self.architecture == "depth_anything_v2":
            return self._infer_depth_anything(frame)

    def _normalize_depth(self, raw_depth: np.ndarray) -> np.ndarray:
        """Normalize depth to 0.0-1.0 range where higher = closer."""
        d_min = raw_depth.min()
        d_max = raw_depth.max()
        if d_max - d_min < 1e-6:
            return np.zeros_like(raw_depth, dtype=np.float32)
        normalized = (raw_depth - d_min) / (d_max - d_min)
        return normalized.astype(np.float32)

    def estimate(self, frame: np.ndarray,
                 left_bound: int = None,
                 right_bound: int = None) -> DepthResult:
        """Run depth estimation and compute per-lane depth analysis."""
        h, w = frame.shape[:2]

        if left_bound is None:
            left_bound = int(w * 0.33)
        if right_bound is None:
            right_bound = int(w * 0.66)

        raw_depth = self._infer(frame)
        depth_map = self._normalize_depth(raw_depth)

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

        center_roi = depth_map[int(h * 0.3):int(h * 0.9), left_bound:right_bound]
        center_clearance = round(lane_avg(center_roi), 3)

        return DepthResult(
            depth_map=depth_map,
            lane_depth=lane_depth,
            center_clearance=center_clearance,
        )
