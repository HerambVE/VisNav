# =============================================================================
# Path Segmentor — Unified Interface for Scene Segmentation
# =============================================================================
# Supports:
#   - SegFormer-B0 (ADE20K / Cityscapes via HuggingFace transformers)
#   - FastSeg / FastSCNN (Cityscapes via fastseg)
# =============================================================================

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class SegmentationResult:
    """Output of path segmentation."""
    walkable_mask: np.ndarray     # Binary mask: 1 = walkable, 0 = not walkable (H x W, uint8)
    caution_mask: np.ndarray      # Caution mask: 1 = walkable but risky (H x W, uint8)
    lane_walkability: dict        # {"left": 0.85, "center": 0.12, "right": 0.72}


class PathSegmentor:
    """Unified path segmentation interface."""

    def __init__(self, profile: dict, device: str = "auto"):
        self.profile = profile
        self.architecture = profile["architecture"]
        self.walkable_ids = set(profile["walkable_class_ids"])
        self.caution_ids = set(profile["caution_class_ids"])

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

        self.model = None
        self.processor = None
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
        else:
            raise ValueError(
                f"Unknown segmentation architecture: {self.architecture}. "
                f"Supported: segformer, fastscnn."
            )

    def _load_segformer(self):
        """Load SegFormer-B0 from HuggingFace."""
        try:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        except ImportError:
            raise ImportError(
                "SegFormer requires the 'transformers' package.\n"
                "Install with: pip install transformers"
            )

        hf_id = self.profile["hf_model_id"]
        print(f"[PathSegmentor] Downloading SegFormer from HuggingFace: {hf_id}")
        self.processor = SegformerImageProcessor.from_pretrained(hf_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(hf_id)
        self.model.to(self.device).eval()

    def _infer_segformer(self, frame: np.ndarray) -> np.ndarray:
        """Run SegFormer inference. Returns class map (H x W)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        h, w = frame.shape[:2]
        upsampled = F.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )

        return upsampled.argmax(dim=1).squeeze().cpu().numpy()

    def _load_fastscnn(self):
        """Load FastSeg (MobileNetV3 LR-ASPP) pretrained on Cityscapes."""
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
        return self.model.predict_one(rgb, device=self.device)

    def _infer(self, frame: np.ndarray) -> np.ndarray:
        """Dispatch to the correct inference method."""
        if self.architecture == "segformer":
            return self._infer_segformer(frame)
        elif self.architecture == "fastscnn":
            return self._infer_fastscnn(frame)

    def segment(self, frame: np.ndarray,
                left_bound: int = None,
                right_bound: int = None) -> SegmentationResult:
        """Run segmentation and compute per-lane walkability."""
        h, w = frame.shape[:2]

        if left_bound is None:
            left_bound = int(w * 0.33)
        if right_bound is None:
            right_bound = int(w * 0.66)

        class_map = self._infer(frame)

        clipped_map = np.clip(class_map, 0, 255)
        walkable_mask = self._walkable_lut[clipped_map]
        caution_mask = self._caution_lut[clipped_map]

        # Evaluate walkability on the bottom half of the frame (closer to the camera)
        bottom_mask = walkable_mask[h // 2:, :]

        def lane_score(mask_region):
            if mask_region.size == 0:
                return 0.0
            return float(np.mean(mask_region))

        lane_walkability = {
            "left": round(lane_score(bottom_mask[:, :left_bound]), 3),
            "center": round(lane_score(bottom_mask[:, left_bound:right_bound]), 3),
            "right": round(lane_score(bottom_mask[:, right_bound:]), 3),
        }

        return SegmentationResult(
            walkable_mask=walkable_mask,
            caution_mask=caution_mask,
            lane_walkability=lane_walkability,
        )
