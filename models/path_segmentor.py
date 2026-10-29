# =============================================================================
# Path Segmentor — Unified Interface for Scene Segmentation
# =============================================================================
# Supports multiple segmentation backends:
#   - SegFormer-B0 (ADE20K)  → INDOOR  (has floor, wall, ceiling classes)
#   - FastSCNN (Cityscapes)  → OUTDOOR (has road, sidewalk classes)
#   - PIDNet-S (Cityscapes)  → OUTDOOR (higher accuracy alternative)
#
# The interface is model-agnostic: all backends return the same outputs
# (walkable mask, lane walkability scores, best direction).
#
# ADDING A NEW SEGMENTATION MODEL:
#   1. Add a profile to SEG_PROFILES in utils/config.py
#   2. Add a _load_<name>() method below
#   3. Add a _infer_<name>() method below
#   4. Register it in _load_model() and _infer()
# =============================================================================

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class SegmentationResult:
    """Output of path segmentation."""
    # Binary mask: 1 = walkable, 0 = not walkable (H x W, uint8)
    walkable_mask: np.ndarray

    # Caution mask: 1 = walkable but risky (stairs, terrain) (H x W, uint8)
    caution_mask: np.ndarray

    # Full class prediction map (H x W, int) — raw model output
    class_map: np.ndarray

    # Per-lane walkability (0.0 to 1.0)
    lane_walkability: dict  # {"left": 0.85, "center": 0.12, "right": 0.72}

    # Suggested direction based on walkability
    best_direction: str  # "left", "center", "right", or "none"


class PathSegmentor:
    """
    Unified path segmentation interface.

    Usage:
        seg = PathSegmentor(profile=SEG_PROFILES["segformer_ade20k"], device="auto")
        result = seg.segment(frame, left_bound=213, right_bound=427)
        print(result.lane_walkability)  # {"left": 0.85, "center": 0.12, "right": 0.72}
        print(result.best_direction)    # "left"
    """

    def __init__(self, profile: dict, device: str = "auto"):
        """
        Args:
            profile: A dict from SEG_PROFILES in config.py
            device: "auto", "cuda", or "cpu"
        """
        self.profile = profile
        self.architecture = profile["architecture"]
        self.walkable_ids = set(profile["walkable_class_ids"])
        self.caution_ids = set(profile["caution_class_ids"])
        self.input_size = profile["input_size"]

        # Resolve device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Precompute lookup tables for fast mask construction
        self._walkable_lut = np.zeros(256, dtype=np.uint8)
        for cid in self.walkable_ids:
            if 0 <= cid < 256:
                self._walkable_lut[cid] = 1

        self._caution_lut = np.zeros(256, dtype=np.uint8)
        for cid in self.caution_ids:
            if 0 <= cid < 256:
                self._caution_lut[cid] = 1

        # Load the model
        self.model = None
        self.processor = None  # for HuggingFace models
        self._load_model()

        print(f"[PathSegmentor] Loaded {self.architecture} on {self.device}")
        print(f"[PathSegmentor] Walkable IDs: {self.walkable_ids}")
        print(f"[PathSegmentor] Caution IDs: {self.caution_ids}")

    def _load_model(self):
        """Load the appropriate model based on architecture."""
        if self.architecture == "segformer":
            self._load_segformer()
        elif self.architecture == "fastscnn":
            self._load_fastscnn()
        elif self.architecture == "pidnet":
            self._load_pidnet()
        else:
            raise ValueError(
                f"Unknown segmentation architecture: {self.architecture}. "
                f"Supported: segformer, fastscnn, pidnet. "
                f"To add a new one, implement _load_<name>() and _infer_<name>()."
            )

    # =========================================================================
    # SegFormer (Indoor — ADE20K)
    # =========================================================================
    def _load_segformer(self):
        """
        Load SegFormer-B0 from HuggingFace.
        Requires: pip install transformers
        """
        try:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        except ImportError:
            raise ImportError(
                "SegFormer requires the 'transformers' package.\n"
                "Install with: pip install transformers\n"
                "If you want to avoid this dependency, use FastSCNN instead "
                "(set mode to 'outdoor' or change SEG_MODEL_NAME in config)."
            )

        hf_id = self.profile["hf_model_id"]
        print(f"[PathSegmentor] Downloading SegFormer from HuggingFace: {hf_id}")
        self.processor = SegformerImageProcessor.from_pretrained(hf_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(hf_id)
        self.model.to(self.device)
        self.model.eval()

    def _infer_segformer(self, frame: np.ndarray) -> np.ndarray:
        """Run SegFormer inference. Returns class map (H x W)."""
        # Convert BGR (OpenCV) to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Preprocess
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Upsample logits to original frame size
        logits = outputs.logits  # (1, num_classes, H/4, W/4)
        h, w = frame.shape[:2]
        upsampled = F.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )

        # Get class predictions
        class_map = upsampled.argmax(dim=1).squeeze().cpu().numpy()  # (H, W)
        return class_map

    # =========================================================================
    # FastSCNN / FastSeg (Outdoor — Cityscapes)
    # =========================================================================
    def _load_fastscnn(self):
        """
        Load FastSeg (MobileNetV3 LR-ASPP) pretrained on Cityscapes (19 classes).
        Requires: pip install fastseg
        """
        try:
            from fastseg import MobileV3Large, MobileV3Small
        except ImportError:
            raise ImportError(
                "Outdoor FastSCNN/FastSeg mode requires the 'fastseg' package.\n"
                "Install with: pip install fastseg"
            )

        variant = self.profile.get("variant", "small")
        print(f"[PathSegmentor] Loading FastSeg ({variant}) pretrained on Cityscapes...")
        if variant == "large":
            self.model = MobileV3Large.from_pretrained()
        else:
            self.model = MobileV3Small.from_pretrained()
        self.model.to(self.device).eval()

    def _infer_fastscnn(self, frame: np.ndarray) -> np.ndarray:
        """Run FastSeg inference. Returns class map (H x W)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        class_map = self.model.predict_one(rgb, device=self.device)
        return class_map

    # =========================================================================
    # PIDNet (Outdoor — Cityscapes, higher accuracy)
    # =========================================================================
    def _load_pidnet(self):
        """
        Load PIDNet-S.

        NOTE FOR IMPLEMENTER:
        Clone https://github.com/XuJiacong/PIDNet
        Download pretrained weights from their releases page.
        """
        # TODO: Implement PIDNet loading
        raise NotImplementedError(
            "PIDNet loading is not yet implemented.\n"
            "To implement:\n"
            "  1. Clone https://github.com/XuJiacong/PIDNet\n"
            "  2. Download PIDNet-S Cityscapes weights\n"
            "  3. Fill in _load_pidnet() and _infer_pidnet()\n"
            "For now, use mode='indoor' which uses SegFormer (fully implemented)."
        )

    def _infer_pidnet(self, frame: np.ndarray) -> np.ndarray:
        """Run PIDNet inference. Returns class map (H x W)."""
        raise NotImplementedError("PIDNet inference not yet implemented.")

    # =========================================================================
    # Unified Interface
    # =========================================================================
    def _infer(self, frame: np.ndarray) -> np.ndarray:
        """Dispatch to the correct inference method."""
        if self.architecture == "segformer":
            return self._infer_segformer(frame)
        elif self.architecture == "fastscnn":
            return self._infer_fastscnn(frame)
        elif self.architecture == "pidnet":
            return self._infer_pidnet(frame)

    def segment(self, frame: np.ndarray,
                left_bound: int = None,
                right_bound: int = None) -> SegmentationResult:
        """
        Run segmentation and compute walkability analysis.

        Args:
            frame: BGR numpy array from cv2 (H, W, 3)
            left_bound: x-coordinate of left lane boundary (pixels)
            right_bound: x-coordinate of right lane boundary (pixels)

        Returns:
            SegmentationResult with walkable mask, lane scores, and direction
        """
        h, w = frame.shape[:2]

        # Default lane boundaries if not provided
        if left_bound is None:
            left_bound = int(w * 0.33)
        if right_bound is None:
            right_bound = int(w * 0.66)

        # Run model inference → get per-pixel class predictions
        class_map = self._infer(frame)  # (H, W) int array

        # Build walkable and caution masks via precomputed LUT
        clipped_map = np.clip(class_map, 0, 255)
        walkable_mask = self._walkable_lut[clipped_map]
        caution_mask = self._caution_lut[clipped_map]

        # Compute per-lane walkability
        # Only look at the BOTTOM HALF of the frame (closer to the robot)
        bottom_half_start = h // 2

        def lane_score(mask_region):
            if mask_region.size == 0:
                return 0.0
            return float(np.mean(mask_region))

        bottom_mask = walkable_mask[bottom_half_start:, :]

        left_score = lane_score(bottom_mask[:, :left_bound])
        center_score = lane_score(bottom_mask[:, left_bound:right_bound])
        right_score = lane_score(bottom_mask[:, right_bound:])

        lane_walkability = {
            "left": round(left_score, 3),
            "center": round(center_score, 3),
            "right": round(right_score, 3),
        }

        # Determine best direction
        scores = [
            ("center", center_score),
            ("left", left_score),
            ("right", right_score),
        ]
        # Prefer center if it's reasonably walkable
        if center_score > 0.60:
            best_direction = "center"
        else:
            # Pick the lane with highest walkability
            scores.sort(key=lambda x: x[1], reverse=True)
            best_score = scores[0][1]
            if best_score < 0.20:
                best_direction = "none"  # all lanes blocked
            else:
                best_direction = scores[0][0]

        return SegmentationResult(
            walkable_mask=walkable_mask,
            caution_mask=caution_mask,
            class_map=class_map,
            lane_walkability=lane_walkability,
            best_direction=best_direction,
        )
