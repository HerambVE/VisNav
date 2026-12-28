# =============================================================================
# Navigation Visualizer
# =============================================================================
# Draws all model outputs and navigation decisions onto the camera frame.
# Produces a single annotated frame for cv2.imshow().
# =============================================================================

import cv2
import numpy as np
from typing import Optional

from models.yolo_detector import Detection
from models.path_segmentor import SegmentationResult
from models.depth_estimator import DepthResult
from core.decision_engine import NavigationCommand, NavAction


# Color constants (BGR)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)

# Navigation action → display properties
ACTION_DISPLAY = {
    NavAction.FORWARD: ("GO FORWARD", COLOR_GREEN),
    NavAction.LEFT: ("GO LEFT <<<", COLOR_YELLOW),
    NavAction.RIGHT: (">>> GO RIGHT", COLOR_YELLOW),
    NavAction.STOP: ("STOP - BLOCKED", COLOR_RED),
    NavAction.EMERGENCY_STOP: ("!!! EMERGENCY STOP !!!", COLOR_RED),
}


class NavigationVisualizer:
    """Draws overlays on the camera frame for debugging and display."""

    def __init__(self,
                 show_seg_overlay: bool = True,
                 show_depth_minimap: bool = True,
                 show_lane_lines: bool = True,
                 show_fps: bool = True,
                 seg_overlay_alpha: float = 0.3):
        self.show_seg_overlay = show_seg_overlay
        self.show_depth_minimap = show_depth_minimap
        self.show_lane_lines = show_lane_lines
        self.show_fps = show_fps
        self.seg_alpha = seg_overlay_alpha

    def draw(self,
             frame: np.ndarray,
             detections: list[Detection],
             classified: dict,
             seg_result: Optional[SegmentationResult],
             depth_result: Optional[DepthResult],
             nav_command: NavigationCommand,
             left_bound: int = None,
             right_bound: int = None,
             fps_text: str = "") -> np.ndarray:
        """Draw all overlays on the frame."""
        display = frame.copy()
        h, w = display.shape[:2]

        if left_bound is None:
            left_bound = int(w * 0.33)
        if right_bound is None:
            right_bound = int(w * 0.66)

        if self.show_seg_overlay and seg_result is not None:
            display = self._draw_seg_overlay(display, seg_result)

        display = self._draw_detections(display, detections, classified)

        if self.show_lane_lines:
            display = self._draw_lane_lines(display, left_bound, right_bound, h)

        if seg_result is not None:
            display = self._draw_lane_scores(
                display, seg_result.lane_walkability,
                left_bound, right_bound, h
            )

        if self.show_depth_minimap and depth_result is not None:
            display = self._draw_depth_minimap(display, depth_result)

        display = self._draw_nav_banner(display, nav_command, w)

        if self.show_fps and fps_text:
            display = self._draw_fps(display, fps_text, h)

        return display

    def _draw_seg_overlay(self, frame: np.ndarray,
                          seg_result: SegmentationResult) -> np.ndarray:
        """Tint walkable pixels green, caution pixels yellow."""
        overlay = frame.copy()
        alpha = np.float32(self.seg_alpha)
        inv_alpha = np.float32(1.0 - self.seg_alpha)

        green_mask = seg_result.walkable_mask.astype(bool)
        if np.any(green_mask):
            overlay[green_mask] = (
                overlay[green_mask].astype(np.float32) * inv_alpha +
                np.array([0, 200, 0], dtype=np.float32) * alpha
            ).astype(np.uint8)

        caution_mask = seg_result.caution_mask.astype(bool)
        if np.any(caution_mask):
            overlay[caution_mask] = (
                overlay[caution_mask].astype(np.float32) * inv_alpha +
                np.array([0, 200, 200], dtype=np.float32) * alpha
            ).astype(np.uint8)

        return overlay

    def _draw_detections(self, frame: np.ndarray,
                         detections: list[Detection],
                         classified: dict) -> np.ndarray:
        """Draw YOLO bounding boxes — red for blocking, green for others."""
        blocking_set = set(id(d) for d in classified.get("blocking", []))

        for det in detections:
            x1, y1, x2, y2 = det.bbox

            if id(det) in blocking_set:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_RED, 3)
                label_text = f"BLOCKING: {det.label} ({det.confidence:.0%})"
                cv2.putText(frame, label_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RED, 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_GREEN, 2)
                label_text = f"{det.label} ({det.confidence:.0%})"
                cv2.putText(frame, label_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_GREEN, 1)

        return frame

    def _draw_lane_lines(self, frame: np.ndarray,
                         left_bound: int, right_bound: int,
                         height: int) -> np.ndarray:
        """Draw vertical lane divider lines."""
        cv2.line(frame, (left_bound, 0), (left_bound, height), COLOR_WHITE, 1)
        cv2.line(frame, (right_bound, 0), (right_bound, height), COLOR_WHITE, 1)
        return frame

    def _draw_lane_scores(self, frame: np.ndarray,
                          lane_walkability: dict,
                          left_bound: int, right_bound: int,
                          height: int) -> np.ndarray:
        """Draw walkability percentage at the bottom of each lane."""
        y_pos = height - 20
        font = cv2.FONT_HERSHEY_SIMPLEX

        lanes = [
            ("L", lane_walkability["left"], left_bound // 2),
            ("C", lane_walkability["center"], (left_bound + right_bound) // 2),
            ("R", lane_walkability["right"], right_bound + (frame.shape[1] - right_bound) // 2),
        ]

        for label, score, x_pos in lanes:
            color = COLOR_GREEN if score > 0.60 else (COLOR_YELLOW if score > 0.20 else COLOR_RED)
            text = f"{label}: {score:.0%}"
            text_size = cv2.getTextSize(text, font, 0.5, 2)[0]
            x = x_pos - text_size[0] // 2

            cv2.rectangle(frame,
                          (x - 4, y_pos - text_size[1] - 4),
                          (x + text_size[0] + 4, y_pos + 4),
                          COLOR_BLACK, -1)
            cv2.putText(frame, text, (x, y_pos), font, 0.5, color, 2)

        return frame

    def _draw_depth_minimap(self, frame: np.ndarray,
                            depth_result: DepthResult) -> np.ndarray:
        """Draw a small colorized depth map in the bottom-right corner."""
        h, w = frame.shape[:2]
        minimap_w = int(w * 0.25)
        minimap_h = int(h * 0.25)

        depth_normalized = (depth_result.depth_map * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_MAGMA)
        depth_small = cv2.resize(depth_color, (minimap_w, minimap_h))

        cv2.rectangle(depth_small, (0, 0),
                      (minimap_w - 1, minimap_h - 1), COLOR_WHITE, 1)

        x_offset = w - minimap_w - 10
        y_offset = h - minimap_h - 40
        frame[y_offset:y_offset + minimap_h,
              x_offset:x_offset + minimap_w] = depth_small

        cv2.putText(frame, "DEPTH", (x_offset, y_offset - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1)

        return frame

    def _draw_nav_banner(self, frame: np.ndarray,
                         nav_command: NavigationCommand,
                         width: int) -> np.ndarray:
        """Draw the navigation command banner at the top of the frame."""
        text, color = ACTION_DISPLAY.get(
            nav_command.action, ("UNKNOWN", COLOR_WHITE)
        )
        font = cv2.FONT_HERSHEY_SIMPLEX

        banner_h = 50
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, banner_h), COLOR_BLACK, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, text, (15, 35), font, 0.9, color, 2)

        conf_text = f"{nav_command.confidence:.0%}"
        cv2.putText(frame, conf_text, (width - 60, 35), font, 0.6, COLOR_WHITE, 1)

        if nav_command.reason:
            cv2.putText(frame, nav_command.reason, (15, banner_h + 18),
                        font, 0.4, COLOR_WHITE, 1)

        return frame

    def _draw_fps(self, frame: np.ndarray, fps_text: str,
                  height: int) -> np.ndarray:
        """Draw FPS counter at the bottom-left."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_pos = height - 45
        text_size = cv2.getTextSize(fps_text, font, 0.4, 1)[0]

        cv2.rectangle(frame,
                      (6, y_pos - text_size[1] - 4),
                      (10 + text_size[0] + 4, y_pos + 4),
                      COLOR_BLACK, -1)
        cv2.putText(frame, fps_text, (10, y_pos), font, 0.4, COLOR_GREEN, 1)

        return frame
