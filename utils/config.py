# =============================================================================
# VNAV C1 Pipeline — Configuration
# =============================================================================
# All tunable parameters for the visual navigation system.
# Supports both INDOOR and OUTDOOR modes with different model weights
# and class mappings.
#
# HOW TO USE:
#   from utils.config import CFG
#   CFG.set_mode("indoor")   # or "outdoor"
#   print(CFG.SEG_WEIGHTS)   # prints the correct weights path for the mode
# =============================================================================

import os
from dataclasses import dataclass, field
from typing import Literal

# Project root (prt1/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "models", "weights")


# =============================================================================
# Segmentation Model Profiles
# =============================================================================
# Each profile defines which model + weights + class mappings to use.
# This makes it trivial to swap between indoor/outdoor or between
# different segmentation architectures.
#
# ADDING A NEW SEGMENTATION MODEL:
#   1. Add a new entry to SEG_PROFILES below
#   2. Implement the model loading in models/path_segmentor.py
#   3. Set SEG_MODEL_NAME in the appropriate mode config
# =============================================================================

SEG_PROFILES = {
    # -------------------------------------------------------------------------
    # INDOOR — SegFormer-B0 on ADE20K (150 classes including floor, wall, etc.)
    # -------------------------------------------------------------------------
    # Why SegFormer-B0 for indoor:
    #   - Pretrained on ADE20K which has "floor", "wall", "ceiling", "door"
    #   - Available on HuggingFace: nvidia/segformer-b0-finetuned-ade-512-512
    #   - 3.7M params, ~15MB — fits edge devices
    #   - FastSCNN does NOT have indoor pretrained weights readily available
    #
    # ADE20K class indices (0-indexed) that count as "walkable":
    #   3  = floor/flooring
    #   6  = road/route
    #   11 = sidewalk/pavement
    #   13 = earth/ground
    #   28 = rug/carpet
    #   29 = field
    #   52 = path
    #   53 = stairs, 59 = stairway, 121 = step (mark as caution)
    # -------------------------------------------------------------------------
    "segformer_ade20k": {
        "architecture": "segformer",
        "variant": "b0",
        "hf_model_id": "nvidia/segformer-b0-finetuned-ade-512-512",
        "weights_file": None,  # loaded from HuggingFace, no local file needed
        "num_classes": 150,
        "input_size": 512,
        "walkable_class_ids": [3, 6, 11, 13, 28, 29, 52],
        "caution_class_ids": [53, 59, 121],  # stairs, stairway, step
        "obstacle_class_ids": [0, 1, 2, 4, 5, 7, 8, 10, 14, 15, 18, 19],
        # wall, building, sky, tree, ceiling, bed, window, cabinet, door, table...
        "class_names": {
            3: "floor", 6: "road", 11: "sidewalk", 13: "ground",
            28: "rug", 29: "field", 52: "path",
            53: "stairs", 59: "stairway", 121: "step",
            0: "wall", 1: "building", 2: "sky", 5: "ceiling", 7: "bed",
        },
    },

    # -------------------------------------------------------------------------
    # OUTDOOR — SegFormer-B0 on Cityscapes (19 classes: road, sidewalk, etc.)
    # -------------------------------------------------------------------------
    "segformer_cityscapes": {
        "architecture": "segformer",
        "variant": "b0",
        "hf_model_id": "nvidia/segformer-b0-finetuned-cityscapes-512-1024",
        "weights_file": None,
        "num_classes": 19,
        "input_size": 512,
        "walkable_class_ids": [0, 1],
        "caution_class_ids": [9],  # terrain
        "obstacle_class_ids": [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
        "class_names": {
            0: "road", 1: "sidewalk", 9: "terrain",
            2: "building", 3: "wall", 4: "fence", 5: "pole",
            6: "traffic_light", 7: "traffic_sign", 11: "person",
            13: "car",
        },
    },

    # -------------------------------------------------------------------------
    # OUTDOOR — FastSCNN on Cityscapes (19 classes: road, sidewalk, etc.)
    # -------------------------------------------------------------------------
    # Why FastSCNN for outdoor:
    #   - Purpose-built for real-time road scene segmentation
    #   - 1.1M params, ~4MB — smallest and fastest option
    #   - Cityscapes pretrained = roads, sidewalks, terrain
    #   - Exports cleanly to ONNX/TFLite/NCNN for edge
    #
    # Cityscapes class indices that count as "walkable":
    #   0 = road
    #   1 = sidewalk
    #   9 = terrain (grass, soil — conditionally walkable)
    # -------------------------------------------------------------------------
    "fastscnn_cityscapes": {
        "architecture": "fastscnn",
        "variant": "default",
        "hf_model_id": None,
        "weights_file": "fastscnn_citys.pth",
        "num_classes": 19,
        "input_size": 512,
        "walkable_class_ids": [0, 1],
        "caution_class_ids": [9],  # terrain
        "obstacle_class_ids": [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
        "class_names": {
            0: "road", 1: "sidewalk", 9: "terrain",
            2: "building", 3: "wall", 4: "fence", 5: "pole",
            6: "traffic_light", 7: "traffic_sign", 11: "person",
            13: "car",
        },
    },

    # -------------------------------------------------------------------------
    # OUTDOOR ALT — PIDNet-S on Cityscapes (better accuracy than FastSCNN)
    # -------------------------------------------------------------------------
    "pidnet_cityscapes": {
        "architecture": "pidnet",
        "variant": "small",
        "hf_model_id": None,
        "weights_file": "pidnet_s_cityscapes.pth",
        "num_classes": 19,
        "input_size": 512,
        "walkable_class_ids": [0, 1],
        "caution_class_ids": [9],
        "obstacle_class_ids": [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
        "class_names": {
            0: "road", 1: "sidewalk", 9: "terrain",
        },
    },

    # -------------------------------------------------------------------------
    # INDOOR ALT — DeepLabV3 MobileNetV3 on ADE20K (torchvision built-in)
    # -------------------------------------------------------------------------
    # Advantage: comes with torchvision, no extra downloads
    # Disadvantage: heavier than SegFormer-B0 (11M params vs 3.7M)
    # -------------------------------------------------------------------------
    "deeplabv3_ade20k": {
        "architecture": "deeplabv3_mobilenetv3",
        "variant": "large",
        "hf_model_id": None,
        "weights_file": None,  # torchvision loads automatically
        "num_classes": 21,  # PASCAL VOC classes (torchvision default)
        "input_size": 512,
        "walkable_class_ids": [],  # VOC doesn't have "floor" — limited for indoor
        "caution_class_ids": [],
        "obstacle_class_ids": [],
        "class_names": {},
        "_note": "torchvision DeepLabV3 is pretrained on PASCAL VOC/COCO, "
                 "NOT ADE20K. For ADE20K you need a separate implementation. "
                 "Included here for reference but segformer_ade20k is preferred for indoor.",
    },
}


# =============================================================================
# Depth Model Profiles
# =============================================================================

DEPTH_PROFILES = {
    # -------------------------------------------------------------------------
    # Lite-Mono Tiny — smallest, fastest, edge-ready
    # -------------------------------------------------------------------------
    "lite_mono_tiny": {
        "architecture": "lite_mono",
        "variant": "tiny",
        "weights_file": "lite-mono-tiny.pth",
        "repo_url": "https://github.com/noahzn/Lite-Mono",
        "params": "2.2M",
        "input_height": 192,
        "input_width": 640,
        "output_type": "relative",  # not metric (no real-world units)
    },

    # -------------------------------------------------------------------------
    # Lite-Mono Small — better quality, still edge-friendly
    # -------------------------------------------------------------------------
    "lite_mono_small": {
        "architecture": "lite_mono",
        "variant": "small",
        "weights_file": "lite-mono-small.pth",
        "repo_url": "https://github.com/noahzn/Lite-Mono",
        "params": "3.1M",
        "input_height": 192,
        "input_width": 640,
        "output_type": "relative",
    },

    # -------------------------------------------------------------------------
    # MiDaS v3.1 Small — good quality, broader training data
    # -------------------------------------------------------------------------
    "midas_small": {
        "architecture": "midas",
        "variant": "v3.1_small",
        "weights_file": None,  # loaded via torch.hub
        "repo_url": "https://github.com/isl-org/MiDaS",
        "params": "20M",
        "input_height": 256,
        "input_width": 256,
        "output_type": "relative",
    },

    # -------------------------------------------------------------------------
    # Depth Anything V2 Small — latest, high quality
    # -------------------------------------------------------------------------
    "depth_anything_v2_small": {
        "architecture": "depth_anything_v2",
        "variant": "small",
        "hf_model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "weights_file": None,
        "params": "24M",
        "input_height": 518,
        "input_width": 518,
        "output_type": "relative",
        "_note": "Heavier than Lite-Mono but significantly better depth quality. "
                 "Use if running on GPU and don't need edge deployment yet.",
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
    FRAME_WIDTH: int = 640   # request from camera (may be overridden by camera)
    FRAME_HEIGHT: int = 480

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
    # Divide the camera view into 3 vertical lanes
    LEFT_LANE_RATIO: float = 0.33
    RIGHT_LANE_RATIO: float = 0.66

    # --- Navigation Thresholds ---
    # Minimum walkable pixel percentage to consider a lane "open"
    WALKABLE_CLEAR_THRESHOLD: float = 0.60   # > 60% = clear
    WALKABLE_BLOCKED_THRESHOLD: float = 0.20  # < 20% = blocked

    # YOLO blocking: object height as fraction of frame height
    BLOCK_HEIGHT_RATIO: float = 0.40

    # Depth danger: relative depth below this = dangerously close
    # (Lite-Mono outputs inverse depth — lower value = farther away)
    DEPTH_DANGER_THRESHOLD: float = 0.8  # tune after testing

    # --- Visualization ---
    SHOW_SEG_OVERLAY: bool = True       # tint walkable area green
    SHOW_DEPTH_MINIMAP: bool = True     # small depth preview in corner
    SHOW_LANE_LINES: bool = True        # vertical lane dividers
    SHOW_FPS: bool = True               # FPS counter
    SEG_OVERLAY_ALPHA: float = 0.3      # transparency of seg overlay

    # --- Window ---
    WINDOW_NAME: str = "VNAV - Visual Navigation AI"

    def set_mode(self, mode: Literal["indoor", "outdoor"]):
        """
        Switch between indoor and outdoor configurations.
        This changes the segmentation model and its class mappings.
        """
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
            self.set_mode(self.mode)  # initialize if not set
        return SEG_PROFILES[self.SEG_MODEL_NAME]

    @property
    def depth_profile(self) -> dict:
        """Get the active depth model profile."""
        return DEPTH_PROFILES[self.DEPTH_MODEL_NAME]

    @property
    def walkable_ids(self) -> list[int]:
        """Class IDs that count as walkable for the active seg model."""
        return self.seg_profile["walkable_class_ids"]

    @property
    def caution_ids(self) -> list[int]:
        """Class IDs that are walkable but risky (stairs, terrain)."""
        return self.seg_profile["caution_class_ids"]


# Global config instance — import this everywhere
CFG = PipelineConfig()
CFG.set_mode("indoor")  # Default to indoor
