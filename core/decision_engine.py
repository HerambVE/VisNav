# =============================================================================
# Navigation Decision Engine
# =============================================================================
# Fuses outputs from all 3 models (YOLO, Segmentation, Depth) into a
# single navigation command.
#
# Decision Priority (highest to lowest):
#   1. EMERGENCY STOP  — Object dangerously close (Depth confirms)
#   2. PATH BLOCKED    — Center lane not walkable (Seg) + obstacles (YOLO)
#   3. CAUTION         — Partial blockage, suggest direction
#   4. PATH CLEAR      — Go forward
#
# The engine is designed to work with partial inputs:
#   - If seg_result is None (not computed this frame), uses cached or YOLO-only
#   - If depth_result is None, falls back to YOLO height-ratio heuristic
# =============================================================================

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from models.yolo_detector import Detection
from models.path_segmentor import SegmentationResult
from models.depth_estimator import DepthResult


class NavAction(Enum):
    """Possible navigation commands."""
    FORWARD = "forward"
    LEFT = "left"
    RIGHT = "right"
    STOP = "stop"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class NavigationCommand:
    """Output of the decision engine."""
    action: NavAction
    confidence: float         # 0.0 to 1.0 — how sure are we
    reason: str               # human-readable explanation
    suggested_direction: str  # "left", "center", "right", "none"

    # Data used to make the decision (for debugging/visualization)
    lane_walkability: Optional[dict] = None   # from segmentation
    lane_depth: Optional[dict] = None         # from depth
    blocking_objects: Optional[list] = None   # from YOLO


class NavigationDecisionEngine:
    """
    Fuses multi-model outputs into navigation decisions.

    Usage:
        engine = NavigationDecisionEngine()
        command = engine.decide(
            detections=yolo_detections,
            classified=yolo_classified,
            seg_result=segmentation_result,   # can be None
            depth_result=depth_result,         # can be None
            frame_width=640, frame_height=480
        )
        print(command.action)   # NavAction.LEFT
        print(command.reason)   # "Center blocked by person, left lane open"
    """

    def __init__(self,
                 walkable_clear_threshold: float = 0.60,
                 walkable_blocked_threshold: float = 0.20,
                 depth_danger_threshold: float = 0.80,
                 block_height_ratio: float = 0.40):
        """
        Args:
            walkable_clear_threshold: Lane walkability above this = clear
            walkable_blocked_threshold: Lane walkability below this = blocked
            depth_danger_threshold: Depth score above this = dangerously close
            block_height_ratio: YOLO bbox height ratio above this = blocking
        """
        self.walkable_clear = walkable_clear_threshold
        self.walkable_blocked = walkable_blocked_threshold
        self.depth_danger = depth_danger_threshold
        self.block_height = block_height_ratio

    def decide(self,
               detections: list[Detection],
               classified: dict,
               seg_result: Optional[SegmentationResult] = None,
               depth_result: Optional[DepthResult] = None,
               frame_width: int = 640,
               frame_height: int = 480) -> NavigationCommand:
        """
        Make a navigation decision by fusing all available model outputs.

        Args:
            detections: All YOLO detections this frame
            classified: Output of YOLODetector.classify_detections()
                        {"blocking": [...], "left": [...], "center": [...], "right": [...]}
            seg_result: Segmentation result (may be None if not computed this frame)
            depth_result: Depth result (may be None if not computed this frame)
            frame_width: Width of the camera frame
            frame_height: Height of the camera frame

        Returns:
            NavigationCommand with action, confidence, and reasoning
        """
        blocking_objects = classified.get("blocking", [])
        blocking_labels = [d.label for d in blocking_objects]

        # =====================================================================
        # Priority 1: EMERGENCY STOP (Depth-based)
        # Something is very close in the center
        # =====================================================================
        if depth_result is not None:
            if depth_result.center_clearance > self.depth_danger:
                return NavigationCommand(
                    action=NavAction.EMERGENCY_STOP,
                    confidence=0.95,
                    reason=f"Object very close ahead (depth: {depth_result.center_clearance:.2f})",
                    suggested_direction="none",
                    lane_walkability=seg_result.lane_walkability if seg_result else None,
                    lane_depth=depth_result.lane_depth,
                    blocking_objects=blocking_labels,
                )

        # =====================================================================
        # Priority 2: YOLO + Segmentation combined analysis
        # =====================================================================
        has_yolo_blocking = len(blocking_objects) > 0

        # Compute side-lane YOLO obstacle penalties (0.0 = clear, up to 1.0 = blocked)
        left_yolo_penalty = min(
            1.0,
            sum((d.height / max(1, frame_height)) for d in classified.get("left", []))
        )
        right_yolo_penalty = min(
            1.0,
            sum((d.height / max(1, frame_height)) for d in classified.get("right", []))
        )

        # Get segmentation data (if available)
        if seg_result is not None:
            center_walkable = seg_result.lane_walkability["center"]
            left_walkable = seg_result.lane_walkability["left"] * (1.0 - left_yolo_penalty * 0.5)
            right_walkable = seg_result.lane_walkability["right"] * (1.0 - right_yolo_penalty * 0.5)
            seg_direction = seg_result.best_direction
        else:
            # No segmentation — rely solely on YOLO lane occupancy
            center_walkable = 0.0 if has_yolo_blocking else 1.0
            left_walkable = max(0.0, 1.0 - left_yolo_penalty)
            right_walkable = max(0.0, 1.0 - right_yolo_penalty)
            seg_direction = "center" if not has_yolo_blocking else None

        # Factor in depth for direction preference (if available)
        if depth_result is not None:
            left_depth = depth_result.lane_depth["left"]
            center_depth = depth_result.lane_depth["center"]
            right_depth = depth_result.lane_depth["right"]
        else:
            left_depth = 0.0
            center_depth = 0.0
            right_depth = 0.0

        # =====================================================================
        # Case A: Center is clear
        # =====================================================================
        if center_walkable > self.walkable_clear and not has_yolo_blocking:
            return NavigationCommand(
                action=NavAction.FORWARD,
                confidence=min(0.95, center_walkable),
                reason="Path clear ahead",
                suggested_direction="center",
                lane_walkability=seg_result.lane_walkability if seg_result else None,
                lane_depth=depth_result.lane_depth if depth_result else None,
                blocking_objects=[],
            )

        # =====================================================================
        # Case B: Center is blocked — find best alternative
        # =====================================================================
        if center_walkable < self.walkable_blocked or has_yolo_blocking:
            # Score each alternative direction
            # Combine walkability (how much floor) with depth (how much open space)
            # Higher walkability = better, Lower depth = better (farther away)
            left_score = left_walkable * (1.0 - left_depth * 0.5)
            right_score = right_walkable * (1.0 - right_depth * 0.5)

            if left_score < self.walkable_blocked and right_score < self.walkable_blocked:
                # Everything is blocked
                reason_parts = []
                if has_yolo_blocking:
                    reason_parts.append(f"Blocked by: {', '.join(blocking_labels)}")
                if seg_result:
                    reason_parts.append(f"No walkable path (L:{left_walkable:.0%} C:{center_walkable:.0%} R:{right_walkable:.0%})")
                return NavigationCommand(
                    action=NavAction.STOP,
                    confidence=0.90,
                    reason=" | ".join(reason_parts) or "All directions blocked",
                    suggested_direction="none",
                    lane_walkability=seg_result.lane_walkability if seg_result else None,
                    lane_depth=depth_result.lane_depth if depth_result else None,
                    blocking_objects=blocking_labels,
                )

            # Pick the better direction
            if left_score > right_score:
                direction = "left"
                action = NavAction.LEFT
                score = left_score
            else:
                direction = "right"
                action = NavAction.RIGHT
                score = right_score

            reason_parts = []
            if has_yolo_blocking:
                reason_parts.append(f"Center blocked by {', '.join(blocking_labels)}")
            else:
                reason_parts.append(f"Center walkability low ({center_walkable:.0%})")
            reason_parts.append(f"Go {direction} ({score:.0%} open)")

            return NavigationCommand(
                action=action,
                confidence=min(0.85, score),
                reason=" -> ".join(reason_parts),
                suggested_direction=direction,
                lane_walkability=seg_result.lane_walkability if seg_result else None,
                lane_depth=depth_result.lane_depth if depth_result else None,
                blocking_objects=blocking_labels,
            )

        # =====================================================================
        # Case C: Center is partially walkable — caution, suggest best lane
        # =====================================================================
        # center_walkable is between blocked_threshold and clear_threshold
        best_lane = max(
            [("left", left_walkable), ("center", center_walkable), ("right", right_walkable)],
            key=lambda x: x[1]
        )

        if best_lane[0] == "center":
            action = NavAction.FORWARD
        elif best_lane[0] == "left":
            action = NavAction.LEFT
        else:
            action = NavAction.RIGHT

        return NavigationCommand(
            action=action,
            confidence=0.60,
            reason=f"Partial obstruction - best path: {best_lane[0]} ({best_lane[1]:.0%} walkable)",
            suggested_direction=best_lane[0],
            lane_walkability=seg_result.lane_walkability if seg_result else None,
            lane_depth=depth_result.lane_depth if depth_result else None,
            blocking_objects=blocking_labels,
        )
