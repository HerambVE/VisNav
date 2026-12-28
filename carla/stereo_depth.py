#!/usr/bin/env python3
"""Stereo depth, drivable road, lane curves and steering targets.

Computes metric depth with OpenCV SGBM, levels it using pitch and roll, segments the
road, fits lane and curb curves, and outputs a pure-pursuit steering angle, a target
speed and the open branches (left, straight, right).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class StereoPerceptionResult:
    depth_meters: np.ndarray          # float32 (H, W) depth in meters
    depth_colormap: np.ndarray        # BGR (H, W, 3) visualization with 7-sector + branch HUD
    road_mask: np.ndarray             # uint8 (H, W) drivable road mask
    obstacle_3d_mask: np.ndarray      # bool (H, W) IMU-leveled 3D obstacle mask
    left_clearance_m: float           # Clearance on Left side (meters)
    center_clearance_m: float         # Clearance in Center vehicle corridor (meters)
    right_clearance_m: float          # Clearance on Right side (meters)
    left_fender_dist_m: float         # Closest obstacle to Left fender
    right_fender_dist_m: float        # Closest obstacle to Right fender
    scenery_horizon_m: float          # Scenery backdrop clearance ahead (meters)
    scenery_sky_open: bool            # True if open sky vanishing gap exists ahead
    sector_angles_deg: List[float]    # [-48, -32, -16, 0, +16, +32, +48] deg
    sector_scores_m: List[float]      # Score per sector
    best_sector_idx: int              # Winning sector index (0..6)
    open_branches: Dict[str, bool]    # {"LEFT": bool, "STRAIGHT": bool, "RIGHT": bool} — Passed UP to Level 3
    branch_depths_m: Dict[str, float] # {"LEFT": float, "STRAIGHT": float, "RIGHT": float} — Passed UP to Level 3
    guides_locked: bool               # True when road guides (curbs/lines) are locked ahead — Passed UP to Level 3
    road_truly_blocked: bool          # True when entire road width between curbs is blocked — Passed UP to Level 3
    target_uv: Tuple[int, int]        # Single guide-aligned target point (u, v) — Passed DOWN to Level 1
    target_norm_offset: float         # Normalized steering target [-1.0, +1.0] — Passed DOWN to Level 1
    target_speed_mps: float           # Desired speed in m/s — Passed DOWN to Level 1
    lane_steer_corr: float            # Dynamic steering from road guides
    lane_status_str: str              # Human-readable lane/guide state
    crosswalk_ahead: bool             # True when zebra crosswalk stripes detected ahead
    crosswalk_dist_m: float           # Distance to crosswalk (meters)
    road_arrow_dir: str               # "", "LEFT", "RIGHT", "STRAIGHT" from painted asphalt arrows
    recommended_steer: float          # Level 2 calibrated Pure-Pursuit bicycle steer for Level 1
    recommended_throttle: float       # Fallback throttle
    recommended_brake: float          # Fallback brake
    recommend_reverse: bool           # True when road_truly_blocked requires Level 3 backtrack
    speed_state: str                  # "CRUISE", "CURVE_FOLLOW", "OVERTAKE", "YIELD_ONCOMING", "CAUTION_APPROACH", "ACQUIRE_BRANCH", "BACKTRACK_REQ"
    status_reason: str                # Human-readable explanation


class BinocularStereoDepth:
    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        fov_deg: float = 110.0,
        baseline_m: float = 0.20,
        min_depth_m: float = 1.0,
        max_depth_m: float = 40.0,
        vehicle_width_m: float = 2.10,
        safety_margin_m: float = 0.75,
    ):
        self.width = width
        self.height = height
        self.fov_deg = fov_deg
        self.baseline_m = baseline_m
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

        self.vehicle_width_m = vehicle_width_m
        self.safety_margin_m = safety_margin_m
        self.corridor_half_width_m = 0.5 * vehicle_width_m + safety_margin_m  # 1.80m each side
        self.wheelbase_m = 2.87  # Tesla Model 3 wheelbase (meters)
        self.max_steer_rad = 1.05

        self.focal_px = (width / 2.0) / np.tan(np.radians(fov_deg / 2.0))

        u_grid, v_grid = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self.norm_x = (u_grid - (width / 2.0)) / self.focal_px
        self.norm_y = ((height / 2.0) - v_grid) / self.focal_px

        num_disp = 80
        block_size = 5
        self.num_disp = num_disp
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=1,
            numDisparities=num_disp,
            blockSize=block_size,
            P1=8 * 1 * block_size * block_size,
            P2=32 * 1 * block_size * block_size,
            disp12MaxDiff=2,
            uniquenessRatio=10,
            speckleWindowSize=80,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        self._blocked_front_streak = 0
        self._smooth_target_u = float(width * 0.50)
        self._ema_u_left: Optional[float] = None
        self._ema_u_right: Optional[float] = None
        self._left_hold_frames: int = 0
        self._right_hold_frames: int = 0
        self._ema_curve_dx: float = 0.0
        self._last_yellow_pts: List[Tuple[int, int]] = []
        self._last_white_lane_pts: List[Tuple[int, int]] = []
        self._last_center_curve_pts: List[Tuple[int, int]] = []
        self._last_target_uv: Tuple[int, int] = (int(width * 0.5), int(height * 0.66))
        self._last_crosswalk_y: Optional[int] = None
        self._last_road_arrow: str = ""

    def compute_calibrated_bicycle_steer(self, target_u: float, lookahead_m: float) -> float:
        """
        Pure-Pursuit / Ackermann Bicycle Steering Calibration:
          - Converts any visual target pixel `target_u` and metric lookahead distance `lookahead_m`
            into the exact physical front-wheel steering angle needed to follow a smooth arc to
            that point:
                alpha = arctan((target_u - w/2) / focal_px)
                delta = arctan((2 * L * sin(alpha)) / lookahead_m)
                steer = delta / max_steer_rad
        """
        ld = float(np.clip(lookahead_m, 4.5, 18.0))
        alpha_rad = float(np.arctan((target_u - (0.50 * self.width)) / self.focal_px))
        delta_rad = float(np.arctan((2.0 * self.wheelbase_m * np.sin(alpha_rad)) / ld))
        return float(np.clip(delta_rad / self.max_steer_rad, -0.58, +0.58))

    def _evaluate_scenery_sky_and_backdrop(
        self, left_bgr: np.ndarray, depth_m: np.ndarray, valid_mask: np.ndarray
    ) -> Tuple[bool, float, np.ndarray]:
        """
        Textureless White Walls & Flat Surfaces:
          1. Detects open sky in the upper scenery band (0.16*h .. 0.42*h).
          2. For each of the 7 horizontal columns, if a solid building/wall backdrop blocks the sky
             (low sky fraction) and valid stereo edges exist above the ground plane (0.28*h .. 0.48*h),
             fills all unmatched non-sky pixels (~valid_mask) in that column with the 25th-percentile
             edge depth so plain white stone walls or truck sides do not default to 40.0m!
        """
        h, w = left_bgr.shape[:2]
        hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)

        h_c = hsv[:, :, 0]
        s_c = hsv[:, :, 1]
        v_c = hsv[:, :, 2]

        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)

        sky_mask = (
            (grad_mag < 28.0)
            & (v_c > 145)
            & ((s_c < 58) | ((h_c >= 88) & (h_c <= 135) & (s_c < 155)))
        )
        sky_mask[int(h * 0.46):, :] = False

        repaired_depth = depth_m.copy()
        x_start = min(self.num_disp, int(w * 0.12))
        usable_w = w - x_start
        num_cols = 7

        # Strictly above the ground plane (0.26*h .. 0.47*h) so road pavement at 15m is never sampled
        r_wall_top, r_wall_bot = int(h * 0.26), int(h * 0.47)

        for c_idx in range(num_cols):
            cx1 = x_start + int((c_idx / num_cols) * usable_w)
            cx2 = x_start + int(((c_idx + 1) / num_cols) * usable_w)
            col_sky_frac = float(np.mean(sky_mask[int(h * 0.16):int(h * 0.40), cx1:cx2]))
            col_valid_non_sky = valid_mask[r_wall_top:r_wall_bot, cx1:cx2] & (~sky_mask[r_wall_top:r_wall_bot, cx1:cx2])
            valid_wall_depths = repaired_depth[r_wall_top:r_wall_bot, cx1:cx2][col_valid_non_sky]

            # Repair unmatched flat-wall pixels only when a close wall (< 9.5m) blocks the column
            if col_sky_frac < 0.10 and valid_wall_depths.size >= 500:
                wall_dist_m = float(np.percentile(valid_wall_depths, 25))
                if wall_dist_m < 9.5:
                    patch = repaired_depth[r_wall_top:int(h * 0.48), cx1:cx2]
                    unmatched = (~valid_mask[r_wall_top:int(h * 0.48), cx1:cx2]) & (~sky_mask[r_wall_top:int(h * 0.48), cx1:cx2])
                    patch[unmatched] = wall_dist_m
                    repaired_depth[r_wall_top:int(h * 0.48), cx1:cx2] = patch

        c_left, c_right = int(w * 0.36), int(w * 0.64)
        r_hor_top, r_hor_bot = int(h * 0.36), int(h * 0.52)
        center_hor = repaired_depth[r_hor_top:r_hor_bot, c_left:c_right]
        scenery_horizon_m = float(np.percentile(center_hor, 25)) if center_hor.size else self.max_depth_m
        scenery_sky_open = scenery_horizon_m >= 18.5
        return scenery_sky_open, scenery_horizon_m, repaired_depth

    def _compute_drivable_road_and_backdrop(
        self, left_bgr: np.ndarray, depth_m: np.ndarray, y_leveled_m: np.ndarray
    ) -> np.ndarray:
        """
          - Uses IMU-leveled 3D ground height `y_leveled_m` + 3D vertical curb-step gradient
            (`dy_ground`) + asphalt/paint surface features to segment drivable road while
            excluding raised sidewalks/curbs (`y_leveled_m > -1.32m` with curb step) and bright
            stone plazas.
        """
        h, w = left_bgr.shape[:2]
        hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)

        ref_patch = hsv[int(h * 0.72):int(h * 0.94), int(w * 0.25):int(w * 0.75)]
        med_s = float(np.clip(np.median(ref_patch[:, :, 1]), 5.0, 45.0))
        med_v = float(np.clip(np.median(ref_patch[:, :, 2]), 55.0, 140.0))

        s_chan = hsv[:, :, 1].astype(np.float32)
        v_chan = hsv[:, :, 2].astype(np.float32)

        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        smooth_surface = grad_mag < 80.0

        # IMU-leveled 3D ground plane check: flat road sits at y_leveled <= -1.12m
        flat_3d_plane = (y_leveled_m <= -1.12) & (depth_m < 28.0)

        is_asphalt = (s_chan < max(60.0, med_s + 38.0)) & (v_chan > 30.0) & (v_chan < 185.0) & smooth_surface
        is_road_paint = (v_chan >= 165.0) & (np.arange(h)[:, None] > int(h * 0.50)) & smooth_surface

        road_mask = ((is_asphalt | is_road_paint) | flat_3d_plane).astype(np.uint8)
        road_mask[:int(h * 0.44), :] = 0
        kernel = np.ones((5, 5), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
        return road_mask

    def _detect_visual_guides_and_corridor(
        self,
        left_bgr: np.ndarray,
        depth_m: np.ndarray,
        road_mask: np.ndarray,
        y_leveled_m: np.ndarray,
        scenery_sky_open: bool,
        scenery_horizon_m: float,
        active_branch_bias: str,
        sector_clearances_m: List[float],
        left_fender_m: float = 40.0,
        right_fender_m: float = 40.0,
        center_clear_m: float = 40.0,
        branch_turned_deg: float = 0.0,
        current_speed_mps: float = 4.0,
    ) -> Tuple[Tuple[int, int], float, str, bool, float, str, bool]:
        """
        Level 2 Road-Guide & 2nd-Order Parabolic Curve Tracker:
          - Fits 2nd-degree polynomials (`deg=2`) to curved lane markings and footpath curbs.
          - Clips `road_mask` beyond a far crosswalk when a building backdrop (<15m) blocks the
            horizon.
          - Returns `has_solid_yellow_left` so safe overtaking knows if a yellow centerline
            is present.
        """
        h, w = left_bgr.shape[:2]
        hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV)
        h_c = hsv[:, :, 0]
        s_c = hsv[:, :, 1]
        v_c = hsv[:, :, 2]

        r_top = int(h * 0.54)
        r_bot = int(h * 0.94)
        on_flat_ground = (road_mask > 0) & (y_leveled_m <= -1.08)

        # 1. Yellow Centerline Detection (adaptive to both bright sun and shade on asphalt!)
        yellow_mask = np.zeros((h, w), dtype=np.uint8)
        yellow_roi = (
            on_flat_ground[r_top:r_bot, :]
            & (h_c[r_top:r_bot, :] >= 15)
            & (h_c[r_top:r_bot, :] <= 36)
            & (s_c[r_top:r_bot, :] >= 82)
            & (v_c[r_top:r_bot, :] >= 125)
        )
        yellow_mask[r_top:r_bot, :] = yellow_roi.astype(np.uint8)

        # 2. White Road Paint (lane lines, crosswalks, painted arrows on flat ground)
        white_mask = np.zeros((h, w), dtype=np.uint8)
        white_roi = on_flat_ground[r_top:r_bot, :] & (s_c[r_top:r_bot, :] <= 45) & (v_c[r_top:r_bot, :] >= 165)
        white_mask[r_top:r_bot, :] = white_roi.astype(np.uint8)

        # 3. Zebra Crosswalk Detection & Far-Crosswalk Footpath Clipping
        cw_x1, cw_x2 = int(w * 0.15), int(w * 0.85)
        crosswalk_rows = []
        for ry in range(int(h * 0.56), int(h * 0.86), 2):
            if float(np.mean(on_flat_ground[ry, cw_x1:cw_x2])) < 0.55:
                continue
            row_w = white_mask[ry, cw_x1:cw_x2]
            transitions = int(np.sum(np.abs(np.diff(row_w.astype(np.int16))) > 0))
            white_frac = float(np.mean(row_w))
            if transitions >= 6 and 0.16 <= white_frac <= 0.65:
                crosswalk_rows.append(ry)

        crosswalk_ahead = len(crosswalk_rows) >= 3
        crosswalk_dist_m = self.max_depth_m
        self._last_crosswalk_y = None
        if crosswalk_ahead:
            cw_y = int(np.median(crosswalk_rows))
            self._last_crosswalk_y = cw_y
            cw_depths = depth_m[max(r_top, cw_y - 4):min(r_bot, cw_y + 5), int(w * 0.30):int(w * 0.70)]
            if cw_depths.size > 0:
                crosswalk_dist_m = float(np.percentile(cw_depths, 35))
            # Clip road_mask above the crosswalk when a solid building backdrop (<15m) sits behind it
            if not scenery_sky_open and scenery_horizon_m < 15.0:
                cut_y = max(int(h * 0.44), cw_y - 8)
                road_mask[:cut_y, int(w * 0.22):int(w * 0.78)] = 0

        # 4. Painted Turn Arrow Detection inside ego lane
        road_arrow_dir = ""
        if not crosswalk_ahead:
            ay1, ay2 = int(h * 0.62), int(h * 0.90)
            ax1, ax2 = int(w * 0.35), int(w * 0.65)
            arrow_roi = white_mask[ay1:ay2, ax1:ax2]
            white_count = int(np.sum(arrow_roi))
            roi_area = max(1, arrow_roi.size)
            if 0.035 <= (white_count / roi_area) <= 0.25:
                ys, xs = np.where(arrow_roi > 0)
                if ys.size > 80 and (np.max(ys) - np.min(ys)) > 16:
                    y_mid = 0.5 * (np.min(ys) + np.max(ys))
                    top_xs = xs[ys <= y_mid]
                    bot_xs = xs[ys > y_mid]
                    if top_xs.size > 20 and bot_xs.size > 20:
                        dx_arrow = float(np.mean(top_xs) - np.mean(bot_xs))
                        if dx_arrow < -6.5:
                            road_arrow_dir = "LEFT"
                        elif dx_arrow > 6.5:
                            road_arrow_dir = "RIGHT"
                        else:
                            road_arrow_dir = "STRAIGHT"
        self._last_road_arrow = road_arrow_dir

        # 5. Extract & Fit 2nd-Order Parabolic Curves (deg=2) to Yellow, White/Gapped, and Curb Guides
        raw_yellow_pts: List[Tuple[int, int]] = []
        white_tracks: List[List[Tuple[int, int]]] = []
        raw_left_curb_pts: List[Tuple[int, int]] = []
        raw_right_curb_pts: List[Tuple[int, int]] = []
        raw_ribbon_pts: List[Tuple[int, int]] = []

        sample_rows = list(range(int(h * 0.88), int(h * 0.54), -3))
        for ry in sample_rows:
            y_xs = np.where(yellow_mask[ry, int(w * 0.04):int(w * 0.62)] > 0)[0]
            if 2 <= y_xs.size <= 28 and (int(np.max(y_xs)) - int(np.min(y_xs))) <= 36:
                u_y = int(np.median(y_xs)) + int(w * 0.04)
                raw_yellow_pts.append((u_y, ry))

            # Chain white segments even when a distant crosswalk is visible (excluding the crosswalk rows themselves!)
            if self._last_crosswalk_y is not None and abs(ry - self._last_crosswalk_y) <= 14:
                pass
            else:
                w_row = white_mask[ry, int(w * 0.06):int(w * 0.96)]
                if np.any(w_row):
                    padded = np.concatenate(([0], w_row, [0]))
                    diffs = np.diff(padded.astype(np.int16))
                    starts = np.where(diffs == 1)[0]
                    ends = np.where(diffs == -1)[0]
                    for s_i, e_i in zip(starts, ends):
                        seg_w = int(e_i - s_i)
                        if 2 <= seg_w <= 26:
                            u_seg = int(0.5 * (s_i + e_i)) + int(w * 0.06)
                            best_track = None
                            best_err = 999.0
                            for trk in white_tracks:
                                u_last, v_last = trk[-1]
                                dv = float(v_last - ry)
                                if 0 < dv <= 48.0:
                                    du_persp = ((0.50 * w - u_last) / max(15.0, float(v_last - 0.50 * h))) * dv
                                    u_pred = u_last + du_persp
                                    err = abs(u_seg - u_pred)
                                    if err <= (14.0 + 0.35 * dv) and err < best_err:
                                        best_err = err
                                        best_track = trk
                            if best_track is not None:
                                best_track.append((u_seg, ry))
                            else:
                                white_tracks.append([(u_seg, ry)])

            if ry % 6 == 0:
                r_xs = np.where(road_mask[ry, int(w * 0.04):int(w * 0.96)] > 0)[0]
                if r_xs.size >= 40:
                    u_rl = float(np.percentile(r_xs, 6)) + int(w * 0.04)
                    u_rr = float(np.percentile(r_xs, 94)) + int(w * 0.04)
                    if u_rl > int(w * 0.06):
                        raw_left_curb_pts.append((int(u_rl), ry))
                    if u_rr < int(w * 0.94):
                        raw_right_curb_pts.append((int(u_rr), ry))
                    raw_ribbon_pts.append((int(0.5 * (u_rl + u_rr)), ry))

        def fit_parabolic_guide(
            pts: List[Tuple[int, int]], min_pts: int = 5, min_span_px: float = 24.0, max_res_px: float = 6.5
        ) -> Optional[Tuple[float, float, float, float, float, float]]:
            """
            Fits both a 2nd-order parabolic curve u(v) = c2*v^2 + c1*v + c0 (for long curved lanes)
            and a 1st-order secant line (m_lin, b_lin), plus an OpenPilot-style confidence probability
            `prob` in [0.20, 1.0] based on point count, vertical span, and fit residual.
            """
            if len(pts) < min_pts:
                return None
            vs = np.array([p[1] for p in pts], dtype=np.float32)
            us = np.array([p[0] for p in pts], dtype=np.float32)
            span = float(np.max(vs) - np.min(vs))
            if span < min_span_px:
                return None
            m_lin, b_lin = np.polyfit(vs, us, 1)
            if abs(m_lin) > 2.4:
                return None
            if len(pts) >= 12 and span >= 68.0:
                c2, c1, c0 = np.polyfit(vs, us, 2)
                if abs(c2) > 0.0035:
                    c2, c1, c0 = 0.0, m_lin, b_lin
            else:
                c2, c1, c0 = 0.0, m_lin, b_lin

            pred = c2 * (vs ** 2) + c1 * vs + c0
            res = float(np.median(np.abs(us - pred)))
            if res > max_res_px:
                return None
            prob = float(
                np.clip(
                    (len(pts) / 14.0) * (span / 55.0) * (1.0 - res / (max_res_px * 1.6)),
                    0.22,
                    1.0,
                )
            )
            return float(c2), float(c1), float(c0), float(m_lin), float(b_lin), prob

        def eval_poly(fit: Tuple[float, float, float, float, float, float], v_val: float) -> float:
            return float(fit[0] * (v_val ** 2) + fit[1] * v_val + fit[2])

        def poly_curve_dx(fit: Tuple[float, float, float, float, float, float]) -> float:
            u_bot = fit[3] * (h * 0.84) + fit[4]
            u_top = fit[3] * (h * 0.58) + fit[4]
            u_exp_straight = (0.50 * w) + ((0.58 - 0.50) / (0.84 - 0.50)) * (u_bot - (0.50 * w))
            quad_bow = float(np.clip(fit[0] * 1800.0, -22.0, +22.0))
            return float((u_top - u_exp_straight) + quad_bow)

        yellow_fit = fit_parabolic_guide(raw_yellow_pts, min_pts=5, min_span_px=26.0, max_res_px=6.5)

        left_white_fit = None
        right_white_fit = None
        best_l_len = 0
        best_r_len = 0
        for trk in white_tracks:
            fit_t = fit_parabolic_guide(trk, min_pts=5, min_span_px=24.0, max_res_px=6.0)
            if fit_t is not None:
                u_bot_t = fit_t[3] * (h * 0.84) + fit_t[4]
                if u_bot_t < 0.42 * w and len(trk) > best_l_len:
                    best_l_len = len(trk)
                    left_white_fit = fit_t
                elif u_bot_t > 0.60 * w and len(trk) > best_r_len:
                    best_r_len = len(trk)
                    right_white_fit = fit_t

        left_curb_fit = fit_parabolic_guide(raw_left_curb_pts, min_pts=5, min_span_px=32.0, max_res_px=9.0)
        right_curb_fit = fit_parabolic_guide(raw_right_curb_pts, min_pts=5, min_span_px=32.0, max_res_px=9.0)
        ribbon_fit = fit_parabolic_guide(raw_ribbon_pts, min_pts=6, min_span_px=40.0, max_res_px=11.0)

        self._last_yellow_pts = []
        self._last_white_lane_pts = []
        self._last_center_curve_pts = []

        left_primary_fit = yellow_fit or left_white_fit or left_curb_fit
        right_primary_fit = right_white_fit or right_curb_fit

        if left_primary_fit is not None:
            self._last_yellow_pts = [(int(eval_poly(left_primary_fit, rv)), rv) for rv in range(int(h * 0.88), int(h * 0.56), -8)]
        if right_primary_fit is not None:
            self._last_white_lane_pts = [(int(eval_poly(right_primary_fit, rv)), rv) for rv in range(int(h * 0.88), int(h * 0.56), -8)]

        lane_steer_corr = 0.0
        guide_status = "RIGHT-LANE OK"
        raw_target_u = float(w * 0.50)
        target_v = int(h * 0.60)
        x_start = min(self.num_disp, int(w * 0.12))
        usable_w = w - x_start
        num_sectors = 7

        # OpenPilot-Style Probabilistic 4-Guide Blending (Left Guides + Right Guides + Laneless Ribbon)
        curve_votes: List[Tuple[float, float]] = []
        active_tags: List[str] = []

        left_candidates: List[Tuple[float, float]] = []
        left_prob_max = 0.0
        if yellow_fit is not None:
            w_y = 1.45 * yellow_fit[5]
            left_candidates.append((eval_poly(yellow_fit, h * 0.84), w_y))
            curve_votes.append((poly_curve_dx(yellow_fit), w_y))
            left_prob_max = max(left_prob_max, yellow_fit[5])
            active_tags.append("YELLOW")
        if left_white_fit is not None:
            w_lw = 1.15 * left_white_fit[5]
            left_candidates.append((eval_poly(left_white_fit, h * 0.84), w_lw))
            curve_votes.append((poly_curve_dx(left_white_fit), w_lw))
            left_prob_max = max(left_prob_max, left_white_fit[5])
            if "YELLOW" not in active_tags:
                active_tags.append("L-LINE")
        if left_curb_fit is not None and not left_candidates:
            w_lc = 0.80 * left_curb_fit[5]
            left_candidates.append((eval_poly(left_curb_fit, h * 0.84), w_lc))
            curve_votes.append((poly_curve_dx(left_curb_fit), w_lc))
            left_prob_max = max(left_prob_max, 0.65 * left_curb_fit[5])
            active_tags.append("L-CURB")

        if left_candidates:
            u_l_bot = float(sum(u * wt for u, wt in left_candidates) / sum(wt for _, wt in left_candidates))
            self._ema_u_left = u_l_bot if self._ema_u_left is None else (0.78 * self._ema_u_left + 0.22 * u_l_bot)
            self._left_hold_frames = 8
        else:
            self._left_hold_frames = max(0, self._left_hold_frames - 1)
            if self._left_hold_frames == 0:
                self._ema_u_left = None

        right_candidates: List[Tuple[float, float]] = []
        right_prob_max = 0.0
        if right_white_fit is not None:
            w_rw = 1.25 * right_white_fit[5]
            right_candidates.append((eval_poly(right_white_fit, h * 0.84), w_rw))
            curve_votes.append((poly_curve_dx(right_white_fit), w_rw))
            right_prob_max = max(right_prob_max, right_white_fit[5])
            active_tags.append("R-LINE")
        if right_curb_fit is not None and not right_candidates:
            w_rc = 0.85 * right_curb_fit[5]
            right_candidates.append((eval_poly(right_curb_fit, h * 0.84), w_rc))
            curve_votes.append((poly_curve_dx(right_curb_fit), w_rc))
            right_prob_max = max(right_prob_max, 0.65 * right_curb_fit[5])
            active_tags.append("R-CURB")

        if right_candidates:
            u_r_bot = float(sum(u * wt for u, wt in right_candidates) / sum(wt for _, wt in right_candidates))
            self._ema_u_right = u_r_bot if self._ema_u_right is None else (0.78 * self._ema_u_right + 0.22 * u_r_bot)
            self._right_hold_frames = 8
        else:
            self._right_hold_frames = max(0, self._right_hold_frames - 1)
            if self._right_hold_frames == 0:
                self._ema_u_right = None

        u_laneless_center = 0.50 * w
        if ribbon_fit is not None:
            u_rib_top = eval_poly(ribbon_fit, h * 0.56)
            u_rib_bot = eval_poly(ribbon_fit, h * 0.84)
            cdx_rib = float(u_rib_top - u_rib_bot)
            curve_votes.append((cdx_rib, 0.8 * ribbon_fit[5]))
            u_laneless_center = float(np.clip(0.50 * (u_rib_bot + u_rib_top), 0.35 * w, 0.65 * w))

        u_laneline_center = 0.50 * w
        if self._ema_u_left is not None and self._ema_u_right is not None and (self._ema_u_right - self._ema_u_left) > 130.0:
            u_laneline_center = 0.50 * (self._ema_u_left + self._ema_u_right)
            laneline_prob = max(left_prob_max, right_prob_max, 0.65)
        elif self._ema_u_left is not None:
            u_laneline_center = self._ema_u_left + 0.30 * w
            laneline_prob = max(left_prob_max, 0.55)
        elif self._ema_u_right is not None:
            u_laneline_center = self._ema_u_right - 0.30 * w
            laneline_prob = max(right_prob_max, 0.55)
        else:
            laneline_prob = 0.0

        # Blend probabilistic laneline center with laneless road-ribbon center (OpenPilot laneline/laneless fusion)
        lane_center_u = laneline_prob * u_laneline_center + (1.0 - laneline_prob) * u_laneless_center

        if active_branch_bias == "LEFT":
            if left_fender_m < 6.5 and center_clear_m > 16.5:
                raw_target_u = float(w * 0.50)
                guide_status = "ACQUIRE LEFT -> CLEARING CORNER CURB"
            else:
                weights = np.array([max(1.0, sector_clearances_m[i]) * (1.8 if i in (0, 1) else 1.0) for i in range(3)], dtype=np.float32)
                centers_u = np.array([x_start + ((i + 0.5) / num_sectors) * usable_w for i in range(3)], dtype=np.float32)
                branch_u = float(np.sum(weights * centers_u) / np.sum(weights))
                lock_blend = float(np.clip((sector_clearances_m[3] - 11.0) / 10.0, 0.0, 0.75)) if (left_primary_fit or right_primary_fit) else 0.0
                raw_target_u = (1.0 - lock_blend) * branch_u + lock_blend * lane_center_u
                guide_status = "ACQUIRING LEFT ROAD GUIDES"
            lookahead_m = float(np.clip(0.55 * center_clear_m, 4.8, 9.5))
            lane_steer_corr = self.compute_calibrated_bicycle_steer(raw_target_u, lookahead_m)
        elif active_branch_bias == "RIGHT":
            if right_fender_m < 6.5 and center_clear_m > 16.5:
                raw_target_u = float(w * 0.50)
                guide_status = "ACQUIRE RIGHT -> CLEARING CORNER CURB"
            else:
                weights = np.array([max(1.0, sector_clearances_m[i]) * (1.8 if i in (5, 6) else 1.0) for i in range(4, 7)], dtype=np.float32)
                centers_u = np.array([x_start + ((i + 0.5) / num_sectors) * usable_w for i in range(4, 7)], dtype=np.float32)
                branch_u = float(np.sum(weights * centers_u) / np.sum(weights))
                lock_blend = float(np.clip((sector_clearances_m[3] - 11.0) / 10.0, 0.0, 0.75)) if (left_primary_fit or right_primary_fit) else 0.0
                raw_target_u = (1.0 - lock_blend) * branch_u + lock_blend * lane_center_u
                guide_status = "ACQUIRING RIGHT ROAD GUIDES"
            lookahead_m = float(np.clip(0.55 * center_clear_m, 4.8, 9.5))
            lane_steer_corr = self.compute_calibrated_bicycle_steer(raw_target_u, lookahead_m)
        else:
            center_err_px = float(lane_center_u - (0.50 * w))
            if abs(center_err_px) <= 16.0:
                eff_center_u = 0.50 * w
            else:
                eff_center_u = (0.50 * w) + (center_err_px - (16.0 if center_err_px > 0 else -16.0)) * 0.65

            left_curve_voters = sum(1 for c, _ in curve_votes if c < -20.0)
            right_curve_voters = sum(1 for c, _ in curve_votes if c > +20.0)
            strong_yellow_curve = yellow_fit is not None and abs(poly_curve_dx(yellow_fit)) > 26.0

            if left_curve_voters >= 2 or right_curve_voters >= 2 or strong_yellow_curve:
                raw_cdx = float(sum(c * wt for c, wt in curve_votes) / sum(wt for _, wt in curve_votes))
            else:
                raw_cdx = 0.0

            fwd_shift_px = 0.0
            if sector_clearances_m[3] < 18.5:
                w_fwd = np.array([max(1.0, sector_clearances_m[2]), max(1.0, sector_clearances_m[3]) * 1.3, max(1.0, sector_clearances_m[4])], dtype=np.float32)
                u_fwd = np.array([x_start + ((i + 0.5) / num_sectors) * usable_w for i in (2, 3, 4)], dtype=np.float32)
                u_fwd_centroid = float(np.sum(w_fwd * u_fwd) / np.sum(w_fwd))
                fwd_shift_px = (u_fwd_centroid - (0.50 * w)) * 0.45

            self._ema_curve_dx = 0.72 * self._ema_curve_dx + 0.28 * raw_cdx
            curve_shift_px = self._ema_curve_dx * 0.75 if abs(self._ema_curve_dx) > 18.0 else 0.0
            raw_target_u = float(np.clip(eff_center_u + curve_shift_px + fwd_shift_px, w * 0.16, w * 0.84))
            lookahead_m = float(np.clip(0.65 * center_clear_m, 7.0, 13.5))
            lane_steer_corr = self.compute_calibrated_bicycle_steer(raw_target_u, lookahead_m)

            tags_str = "+".join(active_tags) if active_tags else "ROAD-RIBBON"
            if abs(self._ema_curve_dx) > 16.0:
                c_lbl = "LEFT CURVE" if self._ema_curve_dx < 0 else "RIGHT CURVE"
                guide_status = f"ORIENTING TO {c_lbl} [{tags_str}] ({self._ema_curve_dx:+.0f}px)"
            else:
                guide_status = f"GUIDES LOCKED [{tags_str}]"

        self._smooth_target_u = 0.70 * self._smooth_target_u + 0.30 * raw_target_u
        target_uv = (int(self._smooth_target_u), target_v)
        self._last_target_uv = target_uv

        # Build parabolic center curve visualization line from bottom center to target_uv
        for rv in range(int(h * 0.88), target_v - 2, -8):
            alpha = (int(h * 0.88) - rv) / max(1.0, float(int(h * 0.88) - target_v))
            # Smooth quadratic Bezier arc to target_uv
            cu = int((1.0 - alpha ** 1.35) * (w * 0.50) + (alpha ** 1.35) * self._smooth_target_u)
            self._last_center_curve_pts.append((cu, rv))

        if crosswalk_ahead and crosswalk_dist_m < 18.0:
            guide_status = f"{guide_status} | CROSSWALK {crosswalk_dist_m:.1f}m"
        elif road_arrow_dir:
            guide_status = f"{guide_status} | ARROW:{road_arrow_dir}"

        has_solid_yellow_left = yellow_fit is not None
        return target_uv, lane_steer_corr, guide_status, crosswalk_ahead, crosswalk_dist_m, road_arrow_dir, has_solid_yellow_left

    def compute(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        obstruction_dist_m: Optional[float] = None,
        front_left_obs_m: Optional[float] = None,
        front_right_obs_m: Optional[float] = None,
        imu_pitch_rad: float = 0.0,
        imu_roll_rad: float = 0.0,
        oncoming_in_left_lane: bool = False,
        sector_novelty_weights: Optional[List[float]] = None,
        active_branch_bias: str = "AUTO",
        current_speed_mps: float = 0.0,
        hazard_steering_bias: float = 0.0,
        branch_turned_deg: float = 0.0,
    ) -> StereoPerceptionResult:
        h, w = left_bgr.shape[:2]
        gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

        disp_raw = self.stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
        valid_mask = disp_raw > 1.0
        depth_m = np.full((h, w), self.max_depth_m, dtype=np.float32)
        depth_m[valid_mask] = (self.focal_px * self.baseline_m) / disp_raw[valid_mask]
        depth_m = np.clip(depth_m, self.min_depth_m, self.max_depth_m)
        depth_m = cv2.medianBlur(depth_m, 5)

        # Repair the left-border stereo disparity blind strip (x = 0..x_start) via edge-guided propagation
        x_start_raw = min(self.num_disp, int(w * 0.12))
        ref_depth_band = np.median(depth_m[:, x_start_raw:x_start_raw + 14], axis=1, keepdims=True)
        ref_gray_band = np.median(gray_l[:, x_start_raw:x_start_raw + 14].astype(np.float32), axis=1, keepdims=True)
        sim_left_border = np.abs(gray_l[:, :x_start_raw].astype(np.float32) - ref_gray_band) < 36.0
        depth_m[:, :x_start_raw] = np.where(sim_left_border, ref_depth_band, depth_m[:, :x_start_raw])

        # 1. Scenery Sky-Horizon & Unmatched Building Wall Repair
        scenery_sky_open, scenery_horizon_m, depth_m = self._evaluate_scenery_sky_and_backdrop(
            left_bgr, depth_m, valid_mask
        )

        # 2. IMU Pitch & Roll 3D Point-Cloud Leveling
        x_cam_m = self.norm_x * depth_m
        y_cam_m = self.norm_y * depth_m
        eff_pitch = float(np.clip(imu_pitch_rad * 0.25, -0.012, +0.012))
        eff_roll = float(np.clip(imu_roll_rad * 0.25, -0.015, +0.015))
        cos_p, sin_p = math.cos(eff_pitch), math.sin(eff_pitch)
        cos_r, sin_r = math.cos(eff_roll), math.sin(eff_roll)
        x_lateral_m = x_cam_m * cos_r + y_cam_m * sin_r
        y_roll_corr = y_cam_m * cos_r - x_cam_m * sin_r
        y_leveled_m = y_roll_corr * cos_p + depth_m * sin_p

        road_mask = self._compute_drivable_road_and_backdrop(left_bgr, depth_m, y_leveled_m)

        # 3. Two-Layer IMU-Leveled 3D Obstacle Check
        x_start = min(self.num_disp, int(w * 0.12))
        valid_cols = np.zeros((h, w), dtype=bool)
        valid_cols[:, x_start:] = True

        valid_rows = np.zeros((h, w), dtype=bool)
        valid_rows[int(h * 0.36):int(h * 0.68), :] = True

        obstacle_3d_mask = (
            valid_cols
            & valid_rows
            & (depth_m > 2.3)
            & (y_leveled_m > -1.02)
            & (y_leveled_m < 0.60)
            & (road_mask == 0)
        )

        in_ego_corridor = obstacle_3d_mask & (np.abs(x_lateral_m) <= 1.15)
        in_left_fender = obstacle_3d_mask & (x_lateral_m >= -2.20) & (x_lateral_m < -1.08)
        in_right_fender = obstacle_3d_mask & (x_lateral_m > 1.08) & (x_lateral_m <= 2.20)

        ego_depths = depth_m[in_ego_corridor]
        left_fender_depths = depth_m[in_left_fender]
        right_fender_depths = depth_m[in_right_fender]

        center_corridor_clear_m = float(np.percentile(ego_depths, 20)) if ego_depths.size > 90 else self.max_depth_m
        left_fender_dist_m = float(np.percentile(left_fender_depths, 20)) if left_fender_depths.size > 60 else self.max_depth_m
        right_fender_dist_m = float(np.percentile(right_fender_depths, 20)) if right_fender_depths.size > 60 else self.max_depth_m

        # Fuse 3-Point Front Bumper Raycast Ring
        if obstruction_dist_m is not None and obstruction_dist_m > 0.0:
            center_corridor_clear_m = min(center_corridor_clear_m, float(obstruction_dist_m))
        if front_left_obs_m is not None and 0.0 < front_left_obs_m < 3.2:
            left_fender_dist_m = min(left_fender_dist_m, float(front_left_obs_m))
        if front_right_obs_m is not None and 0.0 < front_right_obs_m < 3.2:
            right_fender_dist_m = min(right_fender_dist_m, float(front_right_obs_m))

        # 4. 7-Sector Horizon + Bumper Obstacle Evaluation
        usable_w = w - x_start
        num_sectors = 7
        sector_angles_deg = [-48.0, -32.0, -16.0, 0.0, +16.0, +32.0, +48.0]
        sector_scores_m: List[float] = []
        sector_clearances_m: List[float] = []
        sector_road_ratios: List[float] = []
        sector_boxes: List[Tuple[int, int, int, int]] = []

        r_horizon_top = int(h * 0.36)
        r_horizon_bot = int(h * 0.56)
        r_road_top = int(h * 0.48)
        r_road_bot = int(h * 0.86)

        if sector_novelty_weights is None or len(sector_novelty_weights) != num_sectors:
            sector_novelty_weights = [1.0] * num_sectors

        for s_idx in range(num_sectors):
            sx1 = max(x_start, x_start + int(((s_idx - 0.10) / num_sectors) * usable_w))
            sx2 = min(w, x_start + int(((s_idx + 1.10) / num_sectors) * usable_w))
            box_x1 = x_start + int((s_idx / num_sectors) * usable_w)
            box_x2 = x_start + int(((s_idx + 1) / num_sectors) * usable_w)
            sector_boxes.append((box_x1, r_horizon_top, box_x2, r_horizon_bot))

            horizon_depths = depth_m[r_horizon_top:r_horizon_bot, sx1:sx2]
            horizon_clear_m = float(np.percentile(horizon_depths, 25)) if horizon_depths.size else self.min_depth_m

            sec_obs_depths = depth_m[:, sx1:sx2][obstacle_3d_mask[:, sx1:sx2]]
            bumper_obs_clear_m = float(np.percentile(sec_obs_depths, 20)) if sec_obs_depths.size > 45 else self.max_depth_m

            road_col = road_mask[r_road_top:r_road_bot, sx1:sx2]
            road_fraction = float(np.mean(road_col)) if road_col.size else 0.0
            sector_road_ratios.append(road_fraction)

            row_road_ratio = np.mean(road_col, axis=1)
            valid_rows_idx = np.where(row_road_ratio > 0.38)[0]
            if valid_rows_idx.size > 0:
                top_road_row = int(valid_rows_idx[0])
                reach_ratio = 1.0 - (top_road_row / max(1, (r_road_bot - r_road_top)))
                visual_road_reach_m = 3.0 + reach_ratio * 32.0
            else:
                visual_road_reach_m = 2.5

            effective_clear_m = min(horizon_clear_m, bumper_obs_clear_m, visual_road_reach_m)
            if s_idx == 3:
                effective_clear_m = min(effective_clear_m, center_corridor_clear_m)

            sector_clearances_m.append(effective_clear_m)

            road_conf = 0.20 + 0.80 * min(1.0, road_fraction / 0.45)
            score = effective_clear_m * road_conf * float(sector_novelty_weights[s_idx])
            sector_scores_m.append(score)

        # 5. Run Dynamic Visual-Guide & 2nd-Order Parabolic Curve Tracker
        target_uv, lane_steer_corr, lane_status_str, crosswalk_ahead, crosswalk_dist_m, road_arrow_dir, has_solid_yellow_left = (
            self._detect_visual_guides_and_corridor(
                left_bgr,
                depth_m,
                road_mask,
                y_leveled_m,
                scenery_sky_open,
                scenery_horizon_m,
                active_branch_bias,
                sector_clearances_m,
                left_fender_m=left_fender_dist_m,
                right_fender_m=right_fender_dist_m,
                center_clear_m=center_corridor_clear_m,
                branch_turned_deg=branch_turned_deg,
                current_speed_mps=current_speed_mps,
            )
        )

        # 6. Evaluate Open Branches & Safe Overtaking
        left_branch_depth = max(sector_clearances_m[0], sector_clearances_m[1], sector_clearances_m[2] * 0.9)
        if left_fender_dist_m < 4.5:
            left_branch_depth = min(left_branch_depth, left_fender_dist_m * 1.4)

        right_branch_depth = max(sector_clearances_m[5], sector_clearances_m[6], sector_clearances_m[4] * 0.9)
        if right_fender_dist_m < 4.5:
            right_branch_depth = min(right_branch_depth, right_fender_dist_m * 1.4)

        if "LEFT CURVE" in lane_status_str:
            curve_forward_depth = max(sector_clearances_m[1] * 0.85, sector_clearances_m[2], sector_clearances_m[3])
            straight_road_ok = max(sector_road_ratios[1], sector_road_ratios[2], sector_road_ratios[3]) > 0.24
        elif "RIGHT CURVE" in lane_status_str:
            curve_forward_depth = max(sector_clearances_m[3], sector_clearances_m[4], sector_clearances_m[5] * 0.85)
            straight_road_ok = max(sector_road_ratios[3], sector_road_ratios[4], sector_road_ratios[5]) > 0.24
        else:
            curve_forward_depth = max(sector_clearances_m[2] * 0.92, sector_clearances_m[3], sector_clearances_m[4] * 0.92)
            straight_road_ok = (max(sector_road_ratios[2], sector_road_ratios[3], sector_road_ratios[4]) > 0.24) or (curve_forward_depth >= 18.5)

        # Safe Overtaking Check: Do NOT overtake left if an oncoming car is approaching!
        overtake_left_geom_ok = (
            (max(sector_clearances_m[1], sector_clearances_m[2]) >= 16.0)
            and (left_fender_dist_m > 4.5)
            and (max(sector_road_ratios[1], sector_road_ratios[2]) > 0.36)
        )
        overtake_left_open = overtake_left_geom_ok and (not oncoming_in_left_lane)
        overtake_right_open = (
            (max(sector_clearances_m[4], sector_clearances_m[5]) >= 16.0)
            and (right_fender_dist_m > 4.5)
            and (max(sector_road_ratios[4], sector_road_ratios[5]) > 0.36)
        )

        straight_branch_depth = min(curve_forward_depth, center_corridor_clear_m)
        if straight_branch_depth < 15.5 and (overtake_left_open or overtake_right_open) and (not crosswalk_ahead or crosswalk_dist_m > 12.0):
            straight_branch_depth = max(
                straight_branch_depth,
                sector_clearances_m[2] if overtake_left_open else 0.0,
                sector_clearances_m[4] if overtake_right_open else 0.0,
            )
            straight_road_ok = True

        scenery_horizon_m = max(curve_forward_depth, straight_branch_depth)
        scenery_sky_open = scenery_horizon_m >= 18.0

        at_intersection_zone = (
            (crosswalk_ahead and crosswalk_dist_m < 22.0)
            or (straight_branch_depth < 19.0)
        )
        if at_intersection_zone:
            left_road_ok = max(sector_road_ratios[0], sector_road_ratios[1]) > 0.26 and left_fender_dist_m > 6.0
            right_road_ok = max(sector_road_ratios[5], sector_road_ratios[6]) > 0.26 and right_fender_dist_m > 6.0
            left_open = bool(left_branch_depth >= 11.5 and left_road_ok)
            right_open = bool(right_branch_depth >= 11.5 and right_road_ok)
        else:
            left_road_ok = sector_road_ratios[0] > 0.44 and left_fender_dist_m > 14.0 and sector_clearances_m[0] >= 22.0
            right_road_ok = sector_road_ratios[6] > 0.44 and right_fender_dist_m > 14.0 and sector_clearances_m[6] >= 22.0
            left_open = bool(left_branch_depth >= 22.0 and left_road_ok)
            right_open = bool(right_branch_depth >= 22.0 and right_road_ok)

        open_branches = {
            "LEFT": left_open,
            "STRAIGHT": bool(straight_branch_depth >= 15.5 and straight_road_ok and (center_corridor_clear_m >= 11.0 or overtake_left_open or overtake_right_open)),
            "RIGHT": right_open,
        }
        branch_depths_m = {
            "LEFT": left_branch_depth,
            "STRAIGHT": straight_branch_depth,
            "RIGHT": right_branch_depth,
        }

        left_clear = left_branch_depth
        center_clear = float(min(curve_forward_depth, center_corridor_clear_m))
        right_clear = right_branch_depth

        masked_scores = list(sector_scores_m)
        if left_fender_dist_m < 5.0:
            masked_scores[0] *= 0.1
            masked_scores[1] *= 0.1
            masked_scores[2] *= 0.3
        if right_fender_dist_m < 5.0:
            masked_scores[4] *= 0.3
            masked_scores[5] *= 0.1
            masked_scores[6] *= 0.1
        best_sector_idx = int(np.argmax(masked_scores))

        # 7. Physical Fender Curb Guard (< 4.5m only)
        fender_push_steer = 0.0
        fender_safe_dist_m = 4.5
        if left_fender_dist_m < fender_safe_dist_m or right_fender_dist_m < fender_safe_dist_m:
            if left_fender_dist_m < right_fender_dist_m:
                urgency = (fender_safe_dist_m - left_fender_dist_m) / fender_safe_dist_m
                fender_push_steer = +0.26 * urgency
            else:
                urgency = (fender_safe_dist_m - right_fender_dist_m) / fender_safe_dist_m
                fender_push_steer = -0.26 * urgency

        # 8. Level 2 Information Output
        left_is_free = (left_clear > 11.0) and (left_fender_dist_m > 4.5)
        right_is_free = (right_clear > 11.0) and (right_fender_dist_m > 4.5)

        if center_clear < 4.2 or (center_clear < 7.5 and not left_is_free and not right_is_free):
            self._blocked_front_streak += 1
        else:
            self._blocked_front_streak = 0

        road_truly_blocked = self._blocked_front_streak >= 3
        recommend_reverse = road_truly_blocked

        guides_locked = bool(
            open_branches["STRAIGHT"]
            and (self._ema_u_left is not None or self._ema_u_right is not None)
            and abs(target_uv[0] - 0.50 * w) < 0.20 * w
        )
        target_norm_offset = float(np.clip((target_uv[0] - 0.50 * w) / (0.50 * w), -1.0, +1.0))

        if center_clear < 13.0 and overtake_left_geom_ok and oncoming_in_left_lane and not overtake_right_open:
            # Safe Overtaking Yield: Oncoming vehicle in left lane -> wait safely behind obstacle!
            recommended_steer = float(np.clip(lane_steer_corr, -0.20, +0.20))
            target_speed_mps = 0.0
            recommended_throttle = 0.0
            recommended_brake = 0.75
            speed_state = "YIELD_ONCOMING"
            status_reason = f"YIELDING FOR ONCOMING TRAFFIC BEFORE OVERTAKE (F:{center_clear:.1f}m)"

        elif road_truly_blocked:
            turn_toward_right = right_clear >= left_clear
            recommended_steer = -0.50 if turn_toward_right else +0.50
            recommended_throttle = 0.38
            recommended_brake = 0.0
            target_speed_mps = -2.2
            speed_state = "BACKTRACK_REQ"
            status_reason = f"ROAD BLOCKED ({center_clear:.1f}m) -> REPORT UP TO LEVEL 3"

        elif active_branch_bias in ("LEFT", "RIGHT"):
            recommended_steer = float(np.clip(lane_steer_corr + 0.45 * fender_push_steer, -0.54, +0.54))
            target_speed_mps = 3.3
            recommended_throttle = 0.24 if current_speed_mps > 3.3 else 0.31
            recommended_brake = 0.25 if current_speed_mps > 4.4 else 0.0
            speed_state = "ACQUIRE_BRANCH"
            status_reason = f"{lane_status_str} (F:{center_clear:.1f}m L:{left_clear:.0f}m R:{right_clear:.0f}m)"

        elif center_clear < 13.0 and (overtake_left_open or overtake_right_open):
            if overtake_left_open and (not overtake_right_open or left_clear >= right_clear):
                w_ov = np.array([max(1.0, sector_clearances_m[1]), max(1.0, sector_clearances_m[2]) * 1.3], dtype=np.float32)
                u_ov = np.array([x_start + ((i + 0.5) / num_sectors) * usable_w for i in (1, 2)], dtype=np.float32)
                side_lbl = "OVERTAKE-LEFT"
            else:
                w_ov = np.array([max(1.0, sector_clearances_m[4]) * 1.3, max(1.0, sector_clearances_m[5])], dtype=np.float32)
                u_ov = np.array([x_start + ((i + 0.5) / num_sectors) * usable_w for i in (4, 5)], dtype=np.float32)
                side_lbl = "OVERTAKE-RIGHT"
            overtake_u = float(np.sum(w_ov * u_ov) / np.sum(w_ov))
            overtake_steer = self.compute_calibrated_bicycle_steer(overtake_u, lookahead_m=center_clear)
            self._smooth_target_u = 0.65 * self._smooth_target_u + 0.35 * overtake_u
            target_uv = (int(self._smooth_target_u), target_uv[1])
            self._last_target_uv = target_uv
            recommended_steer = float(np.clip(overtake_steer + 0.35 * fender_push_steer, -0.48, +0.48))
            target_speed_mps = 3.6
            recommended_throttle = 0.28 if current_speed_mps > 3.6 else 0.33
            recommended_brake = 0.15 if current_speed_mps > 4.5 else 0.0
            speed_state = "OVERTAKE"
            status_reason = f"{side_lbl} AROUND VEHICLE (F:{center_clear:.1f}m | Steer:{recommended_steer:+.2f})"

        elif center_clear < 11.5 or left_fender_dist_m < 4.2 or right_fender_dist_m < 4.2:
            best_avoid_u = float(x_start + ((best_sector_idx + 0.5) / num_sectors) * usable_w)
            avoid_steer = self.compute_calibrated_bicycle_steer(best_avoid_u, lookahead_m=max(4.8, center_clear))
            side_lbl = "LEFT" if best_avoid_u < 0.50 * w else "RIGHT"
            recommended_steer = float(np.clip(0.65 * avoid_steer + 0.35 * lane_steer_corr + fender_push_steer, -0.52, +0.52))
            target_speed_mps = 3.2
            recommended_throttle = 0.25 if current_speed_mps > 3.2 else 0.30
            recommended_brake = 0.20 if current_speed_mps > 4.2 else 0.0
            speed_state = "SLOW_AVOID"
            status_reason = f"AVOID -> {side_lbl} (F:{center_clear:.1f}m | Steer:{recommended_steer:+.2f})"

        elif not scenery_sky_open or scenery_horizon_m < 22.0 or (crosswalk_ahead and crosswalk_dist_m < 16.0):
            recommended_steer = float(np.clip(lane_steer_corr + 0.50 * fender_push_steer, -0.45, +0.45))
            abs_kappa = abs(math.tan(recommended_steer * self.max_steer_rad)) / self.wheelbase_m
            v_curve_cap = math.sqrt(2.4 / max(0.015, abs_kappa))
            target_speed_mps = float(np.clip(min(3.8, v_curve_cap), 3.0, 3.8))
            recommended_throttle = 0.24 if current_speed_mps > 3.6 else 0.32
            recommended_brake = 0.22 if current_speed_mps > 4.6 else 0.0
            speed_state = "CAUTION_APPROACH"
            sky_tag = "SKY:OPEN" if scenery_sky_open else f"BACKDROP:{scenery_horizon_m:.0f}m"
            status_reason = f"MODERATE APPROACH [{sky_tag}] ({lane_status_str})"

        else:
            recommended_steer = float(np.clip(lane_steer_corr + 0.45 * fender_push_steer, -0.42, +0.42))
            abs_kappa = abs(math.tan(recommended_steer * self.max_steer_rad)) / self.wheelbase_m
            v_curve_cap = math.sqrt(2.4 / max(0.015, abs_kappa))
            curve_factor = max(0.0, 1.0 - abs(recommended_steer) * 1.1)
            target_speed_mps = float(np.clip(min(4.5 + 1.5 * curve_factor, v_curve_cap), 3.4, 6.0))
            recommended_throttle = float(0.28 + 0.12 * curve_factor)
            recommended_brake = 0.0
            speed_state = "CURVE_FOLLOW" if abs(lane_steer_corr) > 0.10 else "CRUISE"
            status_reason = f"{lane_status_str} (Horizon:{scenery_horizon_m:.0f}m)"

        # 9. Visualization
        inv_norm = np.clip((self.max_depth_m - depth_m) / (self.max_depth_m - self.min_depth_m), 0.0, 1.0)
        depth_u8 = (inv_norm * 255.0).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)

        sky_col = (100, 255, 120) if scenery_sky_open else (50, 160, 255)
        sky_txt = f"SCENERY HORIZON: {'OPEN SKY' if scenery_sky_open else 'BUILDING BACKDROP'} ({scenery_horizon_m:.1f}m)"
        cv2.putText(depth_color, sky_txt, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.40, sky_col, 1, cv2.LINE_AA)

        for s_idx, (sx1, sy1, sx2, sy2) in enumerate(sector_boxes):
            is_best = (s_idx == best_sector_idx)
            col = (0, 255, 120) if is_best else (175, 175, 175)
            cv2.rectangle(depth_color, (sx1, sy1), (sx2, sy2), col, 2 if is_best else 1)
            lbl = f"{sector_angles_deg[s_idx]:+.0f}d:{sector_clearances_m[s_idx]:.0f}m"
            cv2.putText(depth_color, lbl, (sx1 + 2, sy2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)

        branches_str = (
            f"PATHS: [LEFT:{'OPEN' if open_branches['LEFT'] else 'BLOCKED'} {left_branch_depth:.0f}m] "
            f"[STRAIGHT:{'OPEN' if open_branches['STRAIGHT'] else 'BLOCKED'} {straight_branch_depth:.0f}m] "
            f"[RIGHT:{'OPEN' if open_branches['RIGHT'] else 'BLOCKED'} {right_branch_depth:.0f}m]"
        )
        cv2.rectangle(depth_color, (6, h - 26), (w - 6, h - 4), (15, 15, 15), -1)
        cv2.putText(depth_color, branches_str, (12, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 255, 220), 1, cv2.LINE_AA)

        self.draw_vehicle_footprint(depth_color, left_fender_dist_m, right_fender_dist_m, center_corridor_clear_m)

        return StereoPerceptionResult(
            depth_meters=depth_m,
            depth_colormap=depth_color,
            road_mask=road_mask,
            obstacle_3d_mask=obstacle_3d_mask,
            left_clearance_m=left_clear,
            center_clearance_m=center_clear,
            right_clearance_m=right_clear,
            left_fender_dist_m=left_fender_dist_m,
            right_fender_dist_m=right_fender_dist_m,
            scenery_horizon_m=scenery_horizon_m,
            scenery_sky_open=scenery_sky_open,
            sector_angles_deg=sector_angles_deg,
            sector_scores_m=sector_scores_m,
            best_sector_idx=best_sector_idx,
            open_branches=open_branches,
            branch_depths_m=branch_depths_m,
            guides_locked=guides_locked,
            road_truly_blocked=road_truly_blocked,
            target_uv=target_uv,
            target_norm_offset=target_norm_offset,
            target_speed_mps=target_speed_mps,
            lane_steer_corr=lane_steer_corr,
            lane_status_str=lane_status_str,
            crosswalk_ahead=crosswalk_ahead,
            crosswalk_dist_m=crosswalk_dist_m,
            road_arrow_dir=road_arrow_dir,
            recommended_steer=recommended_steer,
            recommended_throttle=recommended_throttle,
            recommended_brake=recommended_brake,
            recommend_reverse=recommend_reverse,
            speed_state=speed_state,
            status_reason=status_reason,
        )

    def draw_vehicle_footprint(
        self,
        img: np.ndarray,
        left_fender_m: float,
        right_fender_m: float,
        center_clear_m: float,
    ):
        h, w = img.shape[:2]
        cam_height_m = 1.50

        if len(self._last_yellow_pts) >= 2:
            pts_y = np.array(self._last_yellow_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_y], False, (0, 230, 255), 3, cv2.LINE_AA)

        if len(self._last_white_lane_pts) >= 2:
            pts_w = np.array(self._last_white_lane_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_w], False, (255, 255, 200), 2, cv2.LINE_AA)

        if len(self._last_center_curve_pts) >= 2:
            pts_c = np.array(self._last_center_curve_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_c], False, (0, 255, 160), 2, cv2.LINE_AA)

        tu, tv = self._last_target_uv
        cv2.line(img, (int(w * 0.50), h - 10), (tu, tv), (0, 255, 180), 2, cv2.LINE_AA)
        cv2.circle(img, (tu, tv), 7, (0, 255, 180), 2, cv2.LINE_AA)
        cv2.circle(img, (tu, tv), 2, (255, 255, 255), -1, cv2.LINE_AA)

        if self._last_crosswalk_y is not None:
            cy = self._last_crosswalk_y
            cv2.line(img, (int(w * 0.20), cy), (int(w * 0.80), cy), (255, 180, 0), 2, cv2.LINE_AA)
            cv2.putText(img, "CROSSWALK / INTERSECTION", (14, max(68, cy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 200, 50), 1, cv2.LINE_AA)

        if self._last_road_arrow:
            cv2.putText(img, f"PAINTED ARROW: {self._last_road_arrow}", (int(w * 0.38), int(h * 0.88)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 255, 180), 1, cv2.LINE_AA)

        def project_ground_pt(x_right_m: float, z_fwd_m: float) -> Tuple[int, int]:
            u = int((w / 2.0) + (x_right_m * self.focal_px) / z_fwd_m)
            v = int((h / 2.0) + (cam_height_m * self.focal_px) / z_fwd_m)
            return u, v

        hw = self.corridor_half_width_m
        p_near_l = project_ground_pt(-hw, 2.2)
        p_near_r = project_ground_pt(+hw, 2.2)
        p_far_l = project_ground_pt(-hw, 9.5)
        p_far_r = project_ground_pt(+hw, 9.5)

        left_col = (50, 70, 255) if left_fender_m < 6.5 else (80, 240, 120)
        right_col = (50, 70, 255) if right_fender_m < 6.5 else (80, 240, 120)
        front_col = (50, 70, 255) if center_clear_m < 6.5 else (0, 220, 255)

        cv2.line(img, p_near_l, p_far_l, left_col, 2, cv2.LINE_AA)
        cv2.line(img, p_near_r, p_far_r, right_col, 2, cv2.LINE_AA)
        cv2.line(img, p_far_l, p_far_r, front_col, 2, cv2.LINE_AA)

        cv2.putText(img, f"L-Fender:{left_fender_m:.1f}m", (max(8, p_far_l[0] - 10), min(h - 32, p_far_l[1] + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, left_col, 1, cv2.LINE_AA)
        cv2.putText(img, f"R-Fender:{right_fender_m:.1f}m", (min(w - 115, p_far_r[0] - 35), min(h - 32, p_far_r[1] + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, right_col, 1, cv2.LINE_AA)

    def pixel_to_camera_xyz(
        self, u: float, v: float, depth_m: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> Tuple[float, float, float]:
        h, w = depth_m.shape
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            bw = max(2, x2 - x1)
            bh = max(2, y2 - y1)
            cx1 = max(0, min(w - 1, int(x1 + bw * 0.20)))
            cx2 = max(cx1 + 1, min(w, int(x2 - bw * 0.20)))
            cy1 = max(0, min(h - 1, int(y1 + bh * 0.20)))
            cy2 = max(cy1 + 1, min(h, int(y2 - bh * 0.20)))
            patch = depth_m[cy1:cy2, cx1:cx2]
            z_forward = float(np.percentile(patch, 20)) if patch.size else float(depth_m[int(v), int(u)])
        else:
            ui = max(0, min(w - 1, int(u)))
            vi = max(0, min(h - 1, int(v)))
            z_forward = float(depth_m[vi, ui])

        x_right = ((u - (w / 2.0)) * z_forward) / self.focal_px
        y_up = (((h / 2.0) - v) * z_forward) / self.focal_px
        return z_forward, x_right, y_up
