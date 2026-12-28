# =============================================================================
# VNAV C1 Pipeline — Configuration
# =============================================================================
# All tunable parameters for the visual navigation system.
# Supports both INDOOR and OUTDOOR modes with different model weights
# and class mappings.
# =============================================================================

from dataclasses import dataclass
from typing import Literal


# =============================================================================
# Segmentation Model Profiles
# =============================================================================
# ADE20K (indoor, 0-indexed):
#   Walkable: 3=floor, 6=road, 11=sidewalk, 13=ground, 28=rug, 29=field, 52=path
#   Caution:  53=stairs, 59=stairway, 121=step
# Cityscapes (outdoor, 0-indexed):
#   Walkable: 0=road, 1=sidewalk
#   Caution:  9=terrain
# =============================================================================

SEG_PROFILES = {
    "segformer_ade20k": {
        "architecture": "segformer",
        "hf_model_id": "nvidia/segformer-b0-finetuned-ade-512-512",
        "walkable_class_ids": [3, 6, 11, 13, 28, 29, 52],
        "caution_class_ids": [53, 59, 121],
    },
    "segformer_cityscapes": {
        "architecture": "segformer",
        "hf_model_id": "nvidia/segformer-b0-finetuned-cityscapes-512-1024",
        "walkable_class_ids": [0, 1],
        "caution_class_ids": [9],
    },
    "fastscnn_cityscapes": {
        "architecture": "fastscnn",
        "variant": "small",
        "walkable_class_ids": [0, 1],
        "caution_class_ids": [9],
    },
}


# =============================================================================
# Depth Model Profiles
# =============================================================================

DEPTH_PROFILES = {
    "midas_small": {
        "architecture": "midas",
    },
    "depth_anything_v2_small": {
        "architecture": "depth_anything_v2",
        "hf_model_id": "depth-anything/Depth-Anything-V2-Small-hf",
    },
}


# =============================================================================
# Mode Configurations
# =============================================================================

@dataclass
class PipelineConfig:
    """
    Central configuration for the VNAV C1 pipeline.
    Supports switching between indoor/outdoor modes which changes
    the segmentation model and its class mappings.
    """

    # --- Mode ---
    mode: Literal["indoor", "outdoor"] = "indoor"

    # --- Camera ---
    CAMERA_INDEX: int = 0

    # --- Device ---
    # "auto" = use CUDA if available, else CPU
    # "cuda" = force GPU  |  "cpu" = force CPU
    DEVICE: str = "auto"

    # --- YOLO Object Detection ---
    YOLO_WEIGHTS: str = "yolo11n.pt"
    YOLO_IMGSZ: int = 320
    YOLO_CONFIDENCE: float = 0.25

    # --- Segmentation (set by mode) ---
    SEG_MODEL_NAME: str = ""  # key into SEG_PROFILES
    SEG_EVERY_N_FRAMES: int = 3  # run segmentation every Nth frame

    # --- Depth Estimation ---
    DEPTH_MODEL_NAME: str = "midas_small"  # key into DEPTH_PROFILES
    DEPTH_EVERY_N_FRAMES: int = 5  # run depth every Nth frame

    # --- Lane Division ---
    LEFT_LANE_RATIO: float = 0.33
    RIGHT_LANE_RATIO: float = 0.66

    # --- Navigation Thresholds ---
    WALKABLE_CLEAR_THRESHOLD: float = 0.60   # > 60% = clear
    WALKABLE_BLOCKED_THRESHOLD: float = 0.20  # < 20% = blocked
    BLOCK_HEIGHT_RATIO: float = 0.40         # YOLO bbox height / frame height
    DEPTH_DANGER_THRESHOLD: float = 0.80     # normalized inverse depth > 0.8 = close

    # --- Visualization ---
    SHOW_SEG_OVERLAY: bool = True
    SHOW_DEPTH_MINIMAP: bool = True
    SHOW_LANE_LINES: bool = True
    SHOW_FPS: bool = True
    SEG_OVERLAY_ALPHA: float = 0.3

    # --- Window ---
    WINDOW_NAME: str = "VNAV - Visual Navigation AI"

    def set_mode(self, mode: Literal["indoor", "outdoor"]):
        """Switch between indoor and outdoor configurations."""
        self.mode = mode
        if mode == "indoor":
            self.SEG_MODEL_NAME = "segformer_ade20k"
        elif mode == "outdoor":
            self.SEG_MODEL_NAME = "fastscnn_cityscapes"
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'indoor' or 'outdoor'.")

    @property
    def seg_profile(self) -> dict:
        """Get the active segmentation model profile."""
        if not self.SEG_MODEL_NAME:
            self.set_mode(self.mode)
        return SEG_PROFILES[self.SEG_MODEL_NAME]

    @property
    def depth_profile(self) -> dict:
        """Get the active depth model profile."""
        return DEPTH_PROFILES[self.DEPTH_MODEL_NAME]


# Global config instance
CFG = PipelineConfig()
CFG.set_mode("indoor")
