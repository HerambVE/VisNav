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
# =============================================================================

from dataclasses import dataclass
from enum import Enum
from typing import Optional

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
    confidence: float  # 0.0 to 1.0
    reason: str        # human-readable explanation


class NavigationDecisionEngine:
    """Fuses multi-model outputs into navigation decisions."""

    def __init__(self,
                 walkable_clear_threshold: float = 0.60,
                 walkable_blocked_threshold: float = 0.20,
                 depth_danger_threshold: float = 0.80):
        self.walkable_clear = walkable_clear_threshold
        self.walkable_blocked = walkable_blocked_threshold
        self.depth_danger = depth_danger_threshold

    def decide(self,
               classified: dict,
               seg_result: Optional[SegmentationResult] = None,
               depth_result: Optional[DepthResult] = None,
               frame_height: int = 480) -> NavigationCommand:
        """
        Make a navigation decision by fusing all available model outputs.
        """
        blocking_objects = classified.get("blocking", [])
        blocking_labels = [d.label for d in blocking_objects]

        # Priority 1: EMERGENCY STOP (Depth-based)
        if depth_result is not None and depth_result.center_clearance > self.depth_danger:
            return NavigationCommand(
                action=NavAction.EMERGENCY_STOP,
                confidence=0.95,
                reason=f"Object very close ahead (depth: {depth_result.center_clearance:.2f})",
            )

        # Priority 2: YOLO + Segmentation combined analysis
        has_yolo_blocking = len(blocking_objects) > 0

        left_yolo_penalty = min(
            1.0,
            sum((d.height / max(1, frame_height)) for d in classified.get("left", []))
        )
        right_yolo_penalty = min(
            1.0,
            sum((d.height / max(1, frame_height)) for d in classified.get("right", []))
        )

        if seg_result is not None:
            center_walkable = seg_result.lane_walkability["center"]
            left_walkable = seg_result.lane_walkability["left"] * (1.0 - left_yolo_penalty * 0.5)
            right_walkable = seg_result.lane_walkability["right"] * (1.0 - right_yolo_penalty * 0.5)
        else:
            center_walkable = 0.0 if has_yolo_blocking else 1.0
            left_walkable = max(0.0, 1.0 - left_yolo_penalty)
            right_walkable = max(0.0, 1.0 - right_yolo_penalty)

        if depth_result is not None:
            left_depth = depth_result.lane_depth["left"]
            right_depth = depth_result.lane_depth["right"]
        else:
            left_depth = 0.0
            right_depth = 0.0

        # Case A: Center is clear
        if center_walkable > self.walkable_clear and not has_yolo_blocking:
            return NavigationCommand(
                action=NavAction.FORWARD,
                confidence=min(0.95, center_walkable),
                reason="Path clear ahead",
            )

        # Case B: Center is blocked — find best alternative
        if center_walkable < self.walkable_blocked or has_yolo_blocking:
            left_score = left_walkable * (1.0 - left_depth * 0.5)
            right_score = right_walkable * (1.0 - right_depth * 0.5)

            if left_score < self.walkable_blocked and right_score < self.walkable_blocked:
                reason_parts = []
                if has_yolo_blocking:
                    reason_parts.append(f"Blocked by: {', '.join(blocking_labels)}")
                if seg_result:
                    reason_parts.append(
                        f"No walkable path (L:{left_walkable:.0%} C:{center_walkable:.0%} R:{right_walkable:.0%})"
                    )
                return NavigationCommand(
                    action=NavAction.STOP,
                    confidence=0.90,
                    reason=" | ".join(reason_parts) or "All directions blocked",
                )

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
            )

        # Case C: Center is partially walkable — caution, suggest best lane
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
        )
