#!/usr/bin/env python3
"""CARLA agent entry point: sensors, odometry, control loop and live dashboard.

Runs CARLA in synchronous mode and connects perception, memory and control.
Odometry is a fixed-weight blend of speed, yaw rate and stereo optical flow. Speed,
one yaw-rate input, pitch and roll come from CARLA's true vehicle state.
"""

import argparse
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import queue
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

try:
    import carla
except ImportError:
    py_ver = f"py{sys.version_info.major}.{sys.version_info.minor}"
    for root in glob.glob(os.path.expanduser("~/carla*")) + glob.glob("/opt/carla*"):
        matches = sorted(glob.glob(os.path.join(root, "PythonAPI", "carla", "dist", f"carla-*{py_ver}*-linux-x86_64.egg")))
        if matches:
            sys.path.append(matches[-1])
            break
    import carla

import cv2
import numpy as np

from stereo_depth import BinocularStereoDepth
from perception_dino import DinoV2PerceptionPipeline, ConstantVelocityTracker
from dsptm_memory import DSPTMMemory, snap_to_cardinal_deg, CARDINAL_NAMES


# =============================================================================
# Fused Odometry
# =============================================================================
class StepCounterOdometry:
    """
    Fuses:
      1. Wheel / Kinematic Speed (`forward_speed_mps`)
      2. 6-Axis IMU Gyroscope Yaw Rate & Pitch/Roll (`imu_yaw_rate_rad_s`, `imu_accel_x`)
      3. Stereo 3D Visual Odometry (`prev_gray`, `prev_depth_m` via Lucas-Kanade optical flow)
    Reduces reliance on any single motion source. Drift has not been measured.
    """

    def __init__(self, step_length_m: float = 0.25, focal_px: float = 224.0):
        self.step_length_m = step_length_m
        self.focal_px = focal_px
        self.reset()

    def reset(self):
        self.total_steps = 0
        self.distance_m = 0.0
        self.x = 0.0
        self.y = 0.0
        self.heading_rad = 0.0
        self._accum_dist = 0.0
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_depth: Optional[np.ndarray] = None

    def _estimate_visual_odometry(
        self,
        gray_l: np.ndarray,
        depth_m: np.ndarray,
        dynamic_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Tracks 3D road/structure features between consecutive stereo frames using Lucas-Kanade
        optical flow to estimate true metric forward displacement `ds_vo` and yaw change `dyaw_vo`.
        Masks out vehicle and pedestrian bounding boxes.
        """
        h, w = gray_l.shape[:2]
        vo_ds = None
        vo_dyaw = None

        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[int(h * 0.35):int(h * 0.80), int(w * 0.15):int(w * 0.85)] = 255
        if dynamic_bboxes:
            for bx1, by1, bx2, by2 in dynamic_bboxes:
                mx1 = max(0, bx1 - 8)
                my1 = max(0, by1 - 8)
                mx2 = min(w, bx2 + 8)
                my2 = min(h, by2 + 8)
                roi_mask[my1:my2, mx1:mx2] = 0

        if self._prev_gray is not None and self._prev_pts is not None and self._prev_depth is not None and len(self._prev_pts) >= 12:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray_l, self._prev_pts, None, winSize=(15, 15), maxLevel=2
            )
            if next_pts is not None and status is not None:
                good_old = self._prev_pts[status.flatten() == 1].reshape(-1, 2)
                good_new = next_pts[status.flatten() == 1].reshape(-1, 2)
                if len(good_new) >= 10:
                    # Reject points that land inside dynamic object boxes
                    u_n = np.clip(good_new[:, 0].astype(int), 0, w - 1)
                    v_n = np.clip(good_new[:, 1].astype(int), 0, h - 1)
                    static_keep = roi_mask[v_n, u_n] > 0
                    good_old = good_old[static_keep]
                    good_new = good_new[static_keep]

                if len(good_old) >= 10:
                    du = good_new[:, 0] - good_old[:, 0]
                    vo_dyaw = float(-np.median(du) / self.focal_px)

                    u0 = np.clip(good_old[:, 0].astype(int), 0, w - 1)
                    v0 = np.clip(good_old[:, 1].astype(int), 0, h - 1)
                    u1 = np.clip(good_new[:, 0].astype(int), 0, w - 1)
                    v1 = np.clip(good_new[:, 1].astype(int), 0, h - 1)
                    z0 = self._prev_depth[v0, u0]
                    z1 = depth_m[v1, u1]
                    valid_z = (z0 > 2.5) & (z0 < 22.0) & (z1 > 2.5) & (z1 < 22.0) & (np.abs(z0 - z1) < 2.0)
                    if int(np.sum(valid_z)) >= 6:
                        vo_ds = float(np.median(z0[valid_z] - z1[valid_z]))

        pts = cv2.goodFeaturesToTrack(gray_l, maxCorners=60, qualityLevel=0.04, minDistance=12, mask=roi_mask)
        self._prev_gray = gray_l.copy()
        self._prev_pts = pts
        self._prev_depth = depth_m.copy()
        return vo_ds, vo_dyaw

    def update(
        self,
        forward_speed_mps: float,
        yaw_rate_rad_s: float,
        dt: float,
        reverse: bool = False,
        imu_yaw_rate_rad_s: Optional[float] = None,
        gray_l: Optional[np.ndarray] = None,
        depth_m: Optional[np.ndarray] = None,
        dynamic_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ):
        # 1. Fuse IMU Gyroscope yaw rate with kinematic yaw rate
        eff_yaw_rate = (
            (0.75 * imu_yaw_rate_rad_s + 0.25 * yaw_rate_rad_s)
            if imu_yaw_rate_rad_s is not None
            else yaw_rate_rad_s
        )
        dtheta_imu = eff_yaw_rate * dt

        ds_wheel = max(0.0, forward_speed_mps * dt)
        signed_ds = -ds_wheel if reverse else ds_wheel
        dtheta = dtheta_imu

        # 2. Blend in stereo visual odometry with fixed weights when it agrees with the motion inputs
        if gray_l is not None and depth_m is not None:
            vo_ds, vo_dyaw = self._estimate_visual_odometry(gray_l, depth_m, dynamic_bboxes=dynamic_bboxes)
            if vo_dyaw is not None and abs(yaw_rate_rad_s) < 0.12 and abs(vo_dyaw - dtheta_imu) < math.radians(4.0):
                dtheta = 0.85 * dtheta_imu + 0.15 * vo_dyaw
            if vo_ds is not None and abs(vo_ds - signed_ds) < 0.25:
                signed_ds = 0.85 * signed_ds + 0.15 * vo_ds

        # Midpoint Runge-Kutta integration for accurate curved trajectory tracking
        mid_heading = self.heading_rad + 0.5 * dtheta
        self.heading_rad = (self.heading_rad + dtheta + math.pi) % (2.0 * math.pi) - math.pi
        self.x += signed_ds * math.cos(mid_heading)
        self.y += signed_ds * math.sin(mid_heading)
        step_abs = abs(signed_ds)
        self.distance_m += step_abs

        self._accum_dist += step_abs
        while self._accum_dist >= self.step_length_m:
            self.total_steps += 1
            self._accum_dist -= self.step_length_m

    @property
    def heading_deg(self) -> float:
        return math.degrees(self.heading_rad)


# =============================================================================
# Closed-Loop PID Speed Controller
# =============================================================================
class PIDSpeedController:
    """
    Smooth closed-loop PID longitudinal speed controller with anti-windup and
    IMU pitch gravity feedforward (compensates for uphill/downhill slopes).
    """

    def __init__(self, kp: float = 0.24, ki: float = 0.04, kd: float = 0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._integral = 0.0
        self._prev_err = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_err = 0.0

    def step(
        self,
        target_speed_mps: float,
        current_speed_mps: float,
        dt: float,
        imu_pitch_rad: float = 0.0,
    ) -> Tuple[float, float]:
        """Returns (throttle [0.0..0.48], brake [0.0..1.0])."""
        if target_speed_mps <= 0.05:
            self.reset()
            return 0.0, 0.85

        err = target_speed_mps - current_speed_mps
        self._integral = float(np.clip(self._integral + err * dt, -2.5, +2.5))
        deriv = (err - self._prev_err) / max(0.02, dt)
        self._prev_err = err

        # Gravity pitch feedforward: add throttle uphill (+pitch), add brake downhill (-pitch)
        pitch_ff = 0.35 * math.sin(imu_pitch_rad)
        u = 0.22 + self.kp * err + self.ki * self._integral + self.kd * deriv + pitch_ff

        if err < -0.85:
            # Moving significantly faster than target speed -> apply smooth proportional braking
            brake = float(np.clip(-err * 0.28 - pitch_ff, 0.08, 0.75))
            return 0.0, brake

        throttle = float(np.clip(u, 0.14, 0.45))
        return throttle, 0.0


# =============================================================================
# Shared Live Stream State & Web Dashboard
# =============================================================================
class LiveStreamState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition(self.lock)
        self.latest_jpeg: bytes = b""
        self.frame_id: int = 0
        self.telemetry: dict = {
            "frame": 0,
            "map": "Loading...",
            "steps": 0,
            "distance_m": 0.0,
            "x": 0.0,
            "y": 0.0,
            "yaw_deg": 0.0,
            "speed_kmh": 0.0,
            "obstruction": "CLEAR (>12.0m)",
            "stereo_status": "Initializing...",
            "waypoints_count": 0,
            "objects_count": 0,
            "fused_count": 0,
            "loop_closures": 0,
            "mode": "VISION_EXPLORE",
            "algo": "circle_dfs",
            "paused": False,
        }
        self.mode = "VISION_EXPLORE"
        self.paused = False
        self.manual_throttle = 0.0
        self.manual_steer = 0.0
        self.manual_brake = 0.0
        self.manual_reverse = False
        self.request_reset_odom = False
        self.request_respawn = False
        self.request_return_origin = False
        self.request_toggle_algo = False
        self.request_maneuver: str = ""

    def update_frame(self, jpeg_bytes: bytes, telemetry: dict):
        with self.frame_cond:
            self.latest_jpeg = jpeg_bytes
            self.frame_id += 1
            self.telemetry = telemetry
            self.frame_cond.notify_all()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>VNAV CARLA — Stereo + IMU + DINOv2 + D-SPTM Live Agent</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0d1117;
      color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 12px;
    }
    header {
      width: 100%;
      max-width: 1340px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 10px 18px;
      margin-bottom: 10px;
    }
    .title { font-size: 17px; font-weight: 700; color: #58a6ff; }
    .badge {
      background: #238636;
      color: #fff;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
    }
    .stream-wrap {
      width: 100%;
      max-width: 1340px;
      background: #010409;
      border: 2px solid #30363d;
      border-radius: 8px;
      overflow: hidden;
      text-align: center;
    }
    .stream-wrap img { width: 100%; height: auto; display: block; }
    .panel-bar {
      width: 100%;
      max-width: 1340px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }
    .card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 10px 12px;
    }
    .card h3 {
      font-size: 11px;
      text-transform: uppercase;
      color: #8b949e;
      margin-bottom: 4px;
    }
    .val { font-size: 14px; font-weight: 700; color: #f0f6fc; }
    .controls {
      width: 100%;
      max-width: 1340px;
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 12px 16px;
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
    }
    button {
      background: #21262d;
      color: #c9d1d9;
      border: 1px solid #30363d;
      border-radius: 6px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: #30363d; color: #fff; }
    button.primary { background: #1f6feb; border-color: #1f6feb; color: #fff; }
    button.purple { background: #8957e5; border-color: #8957e5; color: #fff; }
    button.warn { background: #9e6a03; border-color: #9e6a03; color: #fff; }
    .hint { font-size: 12px; color: #8b949e; }
  </style>
</head>
<body>
  <header>
    <div class="title">VNAV CARLA — Stereo + Rear Cam + 4-Sensor Ring + IMU + DINOv2 + D-SPTM Agent</div>
    <div class="badge" id="status-badge">LIVE: VISION_EXPLORE</div>
  </header>

  <div class="stream-wrap">
    <img src="/stream.mjpg" alt="Live CARLA Quad Stream" />
  </div>

  <div class="panel-bar">
    <div class="card">
      <h3>Visual-Inertial Odometry</h3>
      <div class="val" id="odom-steps">0 steps (0.0m)</div>
    </div>
    <div class="card">
      <h3>Internal Pose (from 0,0)</h3>
      <div class="val" id="odom-pose">X: 0.0m | Y: 0.0m | Yaw: 0°</div>
    </div>
    <div class="card">
      <h3>Persistent D-SPTM (SQLite)</h3>
      <div class="val" id="mem-val">0 Waypoints | 0 Objects (0 Fused)</div>
    </div>
    <div class="card">
      <h3>Stereo & 4-Point Bumper</h3>
      <div class="val" id="obs-val">CLEAR</div>
    </div>
    <div class="card">
      <h3>Agent State</h3>
      <div class="val" id="veh-val">0.0 km/h | VISION_EXPLORE</div>
    </div>
  </div>

  <div class="controls">
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button class="purple" onclick="sendCmd({action:'toggle_algo'})" id="btn-algo">Algo: CIRCLE_DFS</button>
      <button class="purple" onclick="sendCmd({action:'return_origin'})">Return to Origin (A*)</button>
      <button onclick="sendCmd({action:'maneuver', name:'TURN_LEFT_90'})">Acquire Left Road</button>
      <button onclick="sendCmd({action:'maneuver', name:'TURN_RIGHT_90'})">Acquire Right Road</button>
      <button onclick="sendCmd({action:'maneuver', name:'U_TURN_180'})">Backtrack to Anchor</button>
      <button class="primary" onclick="sendCmd({action:'toggle_mode'})" id="btn-mode">Switch to MANUAL (WASD)</button>
      <button onclick="sendCmd({action:'toggle_pause'})" id="btn-pause">Pause Agent</button>
      <button onclick="sendCmd({action:'reset_odom'})">Reset Origin (0,0)</button>
      <button class="warn" onclick="sendCmd({action:'respawn'})">Teleport Street</button>
    </div>
    <div class="hint">
      3-Level Hierarchy: <b>Circle-DFS / Trémaux / Yamauchi</b> + 2nd-Order BEV Curve Tracker + PID Speed Control.
    </div>
  </div>

  <script>
    async function sendCmd(payload) {
      try {
        await fetch('/control', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
      } catch (e) {}
    }

    const keys = {};
    function pushManualState() {
      let throttle = 0.0, steer = 0.0, brake = 0.0, reverse = false;
      if (keys['KeyW'] || keys['ArrowUp']) {
        throttle = 0.55;
        reverse = false;
      } else if (keys['KeyS'] || keys['ArrowDown']) {
        throttle = 0.50;
        reverse = true;
      }
      if (keys['Space']) { throttle = 0.0; brake = 1.0; }
      if (keys['KeyA'] || keys['ArrowLeft']) steer = -0.45;
      if (keys['KeyD'] || keys['ArrowRight']) steer = 0.45;
      sendCmd({action: 'manual_input', throttle, steer, brake, reverse});
    }
    window.addEventListener('keydown', (e) => {
      if (e.code === 'KeyM') {
        e.preventDefault();
        sendCmd({action: 'toggle_mode'});
        return;
      }
      if (['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'].includes(e.code)) {
        e.preventDefault();
        if (!keys[e.code]) { keys[e.code] = true; pushManualState(); }
      }
    });
    window.addEventListener('keyup', (e) => {
      if (keys[e.code]) { delete keys[e.code]; pushManualState(); }
    });

    setInterval(async () => {
      try {
        const res = await fetch('/telemetry');
        const t = await res.json();
        document.getElementById('odom-steps').textContent = `${t.steps} steps (${t.distance_m.toFixed(1)}m)`;
        document.getElementById('odom-pose').textContent = `X: ${t.x.toFixed(1)}m | Y: ${t.y.toFixed(1)}m | Yaw: ${t.yaw_deg.toFixed(0)}°`;
        document.getElementById('mem-val').textContent = `${t.waypoints_count} WPs | ${t.objects_count} Objs (${t.fused_count} Fused)`;
        document.getElementById('obs-val').textContent = t.stereo_status;
        document.getElementById('veh-val').textContent = `${t.speed_kmh.toFixed(1)} km/h | ${t.mode}`;
        document.getElementById('btn-mode').textContent = t.mode === 'MANUAL' ? 'Switch to VISION_EXPLORE' : 'Switch to MANUAL (WASD)';
        if (t.algo) document.getElementById('btn-algo').textContent = `Algo: ${t.algo.toUpperCase()}`;
        document.getElementById('btn-pause').textContent = t.paused ? 'Resume Agent' : 'Pause Agent';
        document.getElementById('status-badge').textContent = t.paused ? 'PAUSED' : `LIVE: ${t.mode}`;
      } catch (e) {}
    }, 250);
  </script>
</body>
</html>
"""


def make_http_handler(state: LiveStreamState):
    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            elif self.path.startswith("/telemetry"):
                with state.lock:
                    body = json.dumps(state.telemetry).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            elif self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_sent_id = -1
                try:
                    while True:
                        with state.frame_cond:
                            while state.frame_id == last_sent_id:
                                state.frame_cond.wait(timeout=1.0)
                            jpg = state.latest_jpeg
                            last_sent_id = state.frame_id
                        if not jpg:
                            continue
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/control":
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8"))
                action = data.get("action", "")
                with state.lock:
                    if action == "toggle_mode":
                        state.mode = "MANUAL" if state.mode != "MANUAL" else "VISION_EXPLORE"
                        state.manual_throttle = 0.0
                        state.manual_steer = 0.0
                        state.manual_brake = 0.0
                    elif action == "return_origin":
                        state.request_return_origin = True
                    elif action == "toggle_algo":
                        state.request_toggle_algo = True
                    elif action == "maneuver":
                        state.request_maneuver = str(data.get("name", ""))
                        state.mode = "VISION_EXPLORE"
                    elif action == "toggle_pause":
                        state.paused = not state.paused
                    elif action == "reset_odom":
                        state.request_reset_odom = True
                    elif action == "respawn":
                        state.request_respawn = True
                    elif action == "manual_input":
                        state.mode = "MANUAL"
                        state.manual_throttle = float(data.get("throttle", 0.0))
                        state.manual_steer = float(data.get("steer", 0.0))
                        state.manual_brake = float(data.get("brake", 0.0))
                        state.manual_reverse = bool(data.get("reverse", False))

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            else:
                self.send_error(404)

    return StreamHandler


def _carla_image_to_bgr(image: carla.Image) -> np.ndarray:
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    return arr[:, :, :3].copy()


def _draw_panel_label(img: np.ndarray, title: str, subtitle: str = "", border_color=(60, 200, 100)) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54 if subtitle else 34), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    cv2.putText(out, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, border_color, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 225, 225), 1, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (w - 1, h - 1), border_color, 2)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="VNAV CARLA Stereo + IMU + DINOv2 + D-SPTM Agent")
    parser.add_argument("--host", default="127.0.0.1", help="CARLA host IP (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port (default: 2000)")
    parser.add_argument("--duration", type=float, default=15.0, help="Duration in seconds (default: 15)")
    parser.add_argument("--fps", type=int, default=15, help="Simulation & video FPS (default: 15)")
    parser.add_argument("--panel-width", type=int, default=640, help="Width of each camera panel (default: 640)")
    parser.add_argument("--panel-height", type=int, default=360, help="Height of each camera panel (default: 360)")
    parser.add_argument("--baseline-m", type=float, default=0.20, help="Stereo baseline in meters (default: 0.20m)")
    parser.add_argument("--dino-every", type=int, default=1, help="Run YOLO every N frames (default: 1 = every frame)")
    parser.add_argument("--algo", choices=["circle_dfs", "tremaux", "yamauchi"], default="circle_dfs",
                        help="Exploration algorithm: circle_dfs, tremaux, or yamauchi (default: circle_dfs)")
    parser.add_argument("--circle-radius", type=float, default=95.0,
                        help="Initial and step radius in meters for Expanding-Circle DFS (default: 95.0m)")
    parser.add_argument("--reset-db", action="store_true",
                        help="Wipe existing SQLite map database and start fresh (by default, persistent map is loaded)")
    parser.add_argument("--live", action="store_true", help="Enable real-time MJPEG live web stream + controls")
    parser.add_argument("--live-port", type=int, default=8080, help="Port for live web stream (default: 8080)")
    parser.add_argument("--output-dir", default=os.path.join(os.path.dirname(__file__), "output"),
                        help="Directory to save surveillance video, snapshots, and SQLite DB")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    video_path = os.path.join(args.output_dir, "surveillance_run.mp4")
    snapshot_path = os.path.join(args.output_dir, "surveillance_quad_latest.png")
    sqlite_path = os.path.join(args.output_dir, "dsptm_memory.db")

    print("=" * 72)
    print("  VNAV Autonomous Agent: Stereo + Rear Cam + 4-Sensor Ring + IMU + DINOv2")
    print("=" * 72)

    stream_state = LiveStreamState()
    http_server = None
    if args.live:
        http_server = ThreadingHTTPServer(("0.0.0.0", args.live_port), make_http_handler(stream_state))
        server_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
        server_thread.start()
        print(f"  [LIVE STREAM] Web dashboard active at: http://localhost:{args.live_port}")

    print("  [0/4] Initializing Stereo Engine, YOLO11, Object Tracker, DINOv2 & Persistent SQLite ...")
    stereo_engine = BinocularStereoDepth(
        width=args.panel_width,
        height=args.panel_height,
        fov_deg=110.0,
        baseline_m=args.baseline_m,
    )
    perception = DinoV2PerceptionPipeline(yolo_weights="yolo11n.pt", conf_thresh=0.32, device="auto")
    object_tracker = ConstantVelocityTracker(dt=1.0 / float(args.fps))
    memory = DSPTMMemory(
        db_path=sqlite_path,
        algo=args.algo,
        initial_radius_m=args.circle_radius,
        radius_step_m=args.circle_radius,
        waypoint_spacing_m=3.5,
        junction_exclusion_m=20.0,
        spatial_gate_m=2.5,
        similarity_gate=0.85,
        momentum_alpha=0.80,
        reset_db=args.reset_db,
    )
    if len(memory.waypoints) > 0:
        print(f"        + Loaded Persistent Map from SQLite: {len(memory.waypoints)} Waypoints, {len(memory.objects)} Landmarks")

    print(f"  Connecting to CARLA at {args.host}:{args.port} ...")
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    carla_map = world.get_map()
    print(f"  Connected! Active Map: {carla_map.name}")

    original_settings = world.get_settings()
    spawned_sensors = []
    spawned_vehicles = []
    video_writer = None

    try:
        dt = 1.0 / float(args.fps)
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = dt
        world.apply_settings(settings)

        for actor in world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == "vnav_agent":
                try:
                    actor.destroy()
                except Exception:
                    pass

        # Configure CARLA traffic lights to cycle briskly (Red=4.0s, Yellow=1.5s, Green=14.0s)
        for tl in world.get_actors().filter("traffic.traffic_light*"):
            try:
                tl.set_red_time(4.0)
                tl.set_yellow_time(1.5)
                tl.set_green_time(14.0)
            except Exception:
                pass

        vehicle_bps = bp_lib.filter("vehicle.tesla.model3")
        if not vehicle_bps:
            vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*") if int(bp.get_attribute("number_of_wheels")) == 4]
        vehicle_bp = vehicle_bps[0]
        vehicle_bp.set_attribute("role_name", "vnav_agent")

        spawn_points = carla_map.get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points found on the current CARLA map.")

        spawn_idx = 0
        vehicle = None
        for idx, sp in enumerate(spawn_points):
            vehicle = world.try_spawn_actor(vehicle_bp, sp)
            if vehicle is not None:
                spawn_idx = idx
                break
        if vehicle is None:
            raise RuntimeError("Could not spawn vehicle at any map spawn point.")

        spawned_vehicles.append(vehicle)
        print(f"  [1/4] Spawned Agent Vehicle: {vehicle.type_id}")

        car_bps = [bp for bp in bp_lib.filter("vehicle.*") if int(bp.get_attribute("number_of_wheels")) == 4]
        start_wp = carla_map.get_waypoint(vehicle.get_location(), project_to_road=True)
        for dist_ahead in (14.0, 26.0, 38.0, 52.0):
            if start_wp is None:
                break
            ahead_wps = start_wp.next(dist_ahead)
            if not ahead_wps:
                continue
            wp_ahead = ahead_wps[0]
            side_wp = wp_ahead.get_right_lane() or wp_ahead.get_left_lane()
            if side_wp is not None and side_wp.lane_type == carla.LaneType.Driving:
                tf = side_wp.transform
                tf.location.z += 0.3
                bp = car_bps[len(spawned_vehicles) % len(car_bps)]
                v_side = world.try_spawn_actor(bp, tf)
                if v_side is not None:
                    spawned_vehicles.append(v_side)

        for extra_sp in spawn_points[1:20]:
            if len(spawned_vehicles) >= 10:
                break
            if extra_sp.location.distance(vehicle.get_location()) < 22.0:
                continue
            bp = car_bps[len(spawned_vehicles) % len(car_bps)]
            v_extra = world.try_spawn_actor(bp, extra_sp)
            if v_extra is not None:
                spawned_vehicles.append(v_extra)

        def make_rgb_camera(name: str, transform: carla.Transform, fov: float = 90.0, attach_type=carla.AttachmentType.Rigid):
            cam_bp = bp_lib.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", str(args.panel_width))
            cam_bp.set_attribute("image_size_y", str(args.panel_height))
            cam_bp.set_attribute("fov", str(fov))
            cam_actor = world.spawn_actor(cam_bp, transform, attach_to=vehicle, attachment_type=attach_type)
            spawned_sensors.append(cam_actor)
            q = queue.Queue()
            cam_actor.listen(q.put)
            print(f"        + Attached {name}")
            return q

        print("  [2/4] Attaching Frugal Fault-Tolerant Sensor Suite (Stereo + Rear Cam + 4x Ultrasonic + IMU) ...")
        half_base = args.baseline_m / 2.0

        q_left_eye = make_rgb_camera(
            f"Agent Left Eye  (y = -{half_base:.2f}m, FOV=110 deg)",
            carla.Transform(carla.Location(x=2.0, y=-half_base, z=1.50), carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0)),
            fov=110.0,
        )
        q_right_eye = make_rgb_camera(
            f"Agent Right Eye (y = +{half_base:.2f}m, FOV=110 deg)",
            carla.Transform(carla.Location(x=2.0, y=+half_base, z=1.50), carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0)),
            fov=110.0,
        )
        q_rear_cam = make_rgb_camera(
            "Agent Rear Wide-Angle Backup Camera (FOV=120 deg)",
            carla.Transform(carla.Location(x=-2.3, y=0.0, z=1.30), carla.Rotation(pitch=-8.0, yaw=180.0, roll=0.0)),
            fov=120.0,
        )

        # 4-Point Ultrasonic / ToF Bumper Ring
        bumper_ring = {
            "front_center": {"distance": None, "actor": "None", "frame": -1},
            "front_left": {"distance": None, "actor": "None", "frame": -1},
            "front_right": {"distance": None, "actor": "None", "frame": -1},
            "rear_center": {"distance": None, "actor": "None", "frame": -1},
        }

        def attach_bumper_sensor(key: str, dist_m: float, loc: carla.Location, yaw_deg: float):
            bp = bp_lib.find("sensor.other.obstacle")
            bp.set_attribute("distance", str(dist_m))
            bp.set_attribute("hit_radius", "0.45")
            bp.set_attribute("only_dynamics", "False")
            s = world.spawn_actor(bp, carla.Transform(loc, carla.Rotation(yaw=yaw_deg)), attach_to=vehicle)
            spawned_sensors.append(s)

            def _cb(event, k=key):
                bumper_ring[k]["distance"] = float(event.distance)
                bumper_ring[k]["actor"] = event.other_actor.type_id if event.other_actor else "obstacle"
                bumper_ring[k]["frame"] = int(event.frame)

            s.listen(_cb)

        attach_bumper_sensor("front_center", 12.0, carla.Location(x=2.2, y=0.0, z=0.8), 0.0)
        attach_bumper_sensor("front_left", 3.5, carla.Location(x=2.0, y=-0.85, z=0.8), -12.0)
        attach_bumper_sensor("front_right", 3.5, carla.Location(x=2.0, y=+0.85, z=0.8), +12.0)
        attach_bumper_sensor("rear_center", 10.0, carla.Location(x=-2.3, y=0.0, z=0.8), 180.0)
        print("        + Attached 4-Point Bumper Ring (Front-Center, Front-Left, Front-Right, Rear-Center)")

        # 6-Axis MEMS IMU Sensor
        imu_bp = bp_lib.find("sensor.other.imu")
        imu_sensor = world.spawn_actor(imu_bp, carla.Transform(carla.Location(x=0.0, y=0.0, z=1.0)), attach_to=vehicle)
        spawned_sensors.append(imu_sensor)
        latest_imu = {"gyro_z_rad_s": 0.0, "accel_x": 0.0, "pitch_rad": 0.0, "roll_rad": 0.0}

        def _on_imu(imu_data):
            # In CARLA left-handed Z-up frame, negate gyroscope.z so +CCW matches standard 2D map math
            latest_imu["gyro_z_rad_s"] = -float(imu_data.gyroscope.z)
            latest_imu["accel_x"] = float(imu_data.accelerometer.x)
            rot = imu_data.transform.rotation
            latest_imu["pitch_rad"] = math.radians(float(rot.pitch))
            latest_imu["roll_rad"] = math.radians(float(rot.roll))

        imu_sensor.listen(_on_imu)
        print("        + Attached 6-Axis MEMS IMU Sensor (Pitch, Roll, Gyroscope, Accelerometer)")

        print("  [3/4] Attaching Operator Surveillance Cameras ...")
        q_chase_cam = make_rgb_camera(
            "Surveillance 3rd-Person Chase Camera",
            carla.Transform(carla.Location(x=-6.5, y=0.0, z=3.2), carla.Rotation(pitch=-15.0, yaw=0.0, roll=0.0)),
            fov=95.0,
            attach_type=carla.AttachmentType.SpringArmGhost,
        )
        q_bird_cam = make_rgb_camera(
            "Surveillance Bird's-Eye Overhead Camera",
            carla.Transform(carla.Location(x=0.0, y=0.0, z=24.0), carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)),
            fov=90.0,
            attach_type=carla.AttachmentType.Rigid,
        )

        quad_w = args.panel_width * 2
        quad_h = args.panel_height * 2
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, float(args.fps), (quad_w, quad_h))

        odometry = StepCounterOdometry(step_length_m=0.25, focal_px=stereo_engine.focal_px)
        pid_speed = PIDSpeedController(kp=0.24, ki=0.04, kd=0.05)
        continuous_live = args.live
        total_frames = 0 if continuous_live else max(1, int(args.duration * args.fps))

        cached_overlay_boxes = []
        smooth_visual_steer = 0.0
        closest_yolo_in_corridor_m = None
        oncoming_in_left_lane = False
        lead_one_dist_m: Optional[float] = None
        lead_one_speed_mps: float = 0.0
        stuck_ticks = 0

        # Traffic Sign & Traffic Light Compliance State
        active_signal_state = ""  # "", "STOP_SIGN", "RED_LIGHT", "YELLOW_LIGHT", "GREEN_LIGHT"
        active_signal_obj_id = -1
        active_signal_dist_m = 99.0
        signal_wait_ticks = 0
        cleared_stop_sign_ids = set()
        cleared_signal_zones = []

        last_algo_decision = f"[{args.algo.upper()}] DYNAMIC VISUAL-GUIDE FOLLOW"

        if continuous_live:
            print(f"  [4/4] Streaming LIVE at http://localhost:{args.live_port} (Press Ctrl+C to stop) ...")
        else:
            print(f"  [4/4] Recording {total_frames} frames ({args.duration:.1f}s @ {args.fps} FPS) ...")

        frame_idx = 0
        while True:
            frame_idx += 1
            if not continuous_live and frame_idx > total_frames:
                break

            # =================================================================
            # Step 1: Tick Simulator & Read Synchronized Sensors (Zero Latency!)
            # =================================================================
            world_frame = world.tick()

            img_left = _carla_image_to_bgr(q_left_eye.get(timeout=5.0))
            img_right = _carla_image_to_bgr(q_right_eye.get(timeout=5.0))
            img_rear = _carla_image_to_bgr(q_rear_cam.get(timeout=5.0))
            img_chase = _carla_image_to_bgr(q_chase_cam.get(timeout=5.0))
            img_bird = _carla_image_to_bgr(q_bird_cam.get(timeout=5.0))

            vel = vehicle.get_velocity()
            ang_vel = vehicle.get_angular_velocity()
            ctrl = vehicle.get_control()
            speed_mps = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
            yaw_rate_rad_s = -math.radians(ang_vel.z)
            imu_pitch = latest_imu["pitch_rad"]
            imu_roll = latest_imu["roll_rad"]
            imu_gyro_z = latest_imu["gyro_z_rad_s"]

            # Read 4-Point Ultrasonic Bumper Ring
            def get_bumper_dist(key: str) -> Optional[float]:
                b = bumper_ring[key]
                if b["distance"] is not None and (world_frame - b["frame"]) <= 4:
                    return float(b["distance"])
                return None

            fc_obs = get_bumper_dist("front_center")
            fl_obs = get_bumper_dist("front_left")
            fr_obs = get_bumper_dist("front_right")
            rear_obs_dist = get_bumper_dist("rear_center")

            obs_dist = fc_obs
            if obs_dist is not None:
                obs_text = f"Bumper: {obs_dist:.2f}m ({bumper_ring['front_center']['actor']})"
            elif closest_yolo_in_corridor_m is not None:
                obs_dist = closest_yolo_in_corridor_m
                obs_text = f"Corridor Obstacle: {obs_dist:.2f}m"
            else:
                obs_text = "Obstruction: CLEAR (>12m)"

            # =================================================================
            # Step 2: Level 2 Road-Guide & IMU-Leveled Stereo Perception
            # =================================================================
            novelty_weights = memory.compute_frontier_novelty_weights(
                odometry.x, odometry.y, odometry.heading_rad, [-48.0, -32.0, -16.0, 0.0, +16.0, +32.0, +48.0]
            )
            branch_turned_deg = (
                abs(((math.degrees(odometry.heading_rad) - math.degrees(memory.branch_start_yaw_rad) + 180.0) % 360.0) - 180.0)
                if memory.active_branch_bias in ("LEFT", "RIGHT")
                else 0.0
            )
            last_stereo_res = stereo_engine.compute(
                img_left,
                img_right,
                obstruction_dist_m=obs_dist,
                front_left_obs_m=fl_obs,
                front_right_obs_m=fr_obs,
                imu_pitch_rad=imu_pitch,
                imu_roll_rad=imu_roll,
                oncoming_in_left_lane=oncoming_in_left_lane,
                sector_novelty_weights=novelty_weights,
                active_branch_bias=memory.active_branch_bias,
                current_speed_mps=speed_mps,
                branch_turned_deg=branch_turned_deg,
            )

            # Update Fused Odometry
            gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
            dyn_boxes = [b for b, m_obj, _, _, _ in cached_overlay_boxes if m_obj.label in ("car", "truck", "bus", "person", "bicycle", "motorcycle")]
            odometry.update(
                speed_mps,
                yaw_rate_rad_s,
                dt,
                reverse=ctrl.reverse,
                imu_yaw_rate_rad_s=imu_gyro_z,
                gray_l=gray_left,
                depth_m=last_stereo_res.depth_meters,
                dynamic_bboxes=dyn_boxes,
            )

            # =================================================================
            # Step 3: Every-Frame YOLO + 3D Anomaly + Object Tracker + DINOv2
            # =================================================================
            if frame_idx == 1 or frame_idx % max(1, args.dino_every) == 0:
                need_wp = (
                    memory.current_wp_id is None
                    or memory.current_wp_id not in memory.waypoints
                    or math.hypot(
                        odometry.x - memory.waypoints[memory.current_wp_id].x,
                        odometry.y - memory.waypoints[memory.current_wp_id].y,
                    ) >= memory.waypoint_spacing_m
                )
                if need_wp:
                    scene_vec = perception.extract_scene_embedding(img_left)
                    safe_wp = (
                        frame_idx == 1
                        or (last_stereo_res.center_clearance_m > 9.0 and memory.dfs_phase != "BACKTRACK_TO_ANCHOR")
                    )
                    _, corrected_pose = memory.update_waypoint(
                        steps=odometry.total_steps,
                        x=odometry.x,
                        y=odometry.y,
                        yaw_rad=odometry.heading_rad,
                        scene_embedding=scene_vec,
                        is_safe_to_record=safe_wp,
                    )
                    if corrected_pose is not None:
                        odometry.x, odometry.y, odometry.heading_rad = corrected_pose

                detections = perception.detect_objects(
                    img_left,
                    max_objects=32,
                    obstacle_3d_mask=last_stereo_res.obstacle_3d_mask,
                    depth_m=last_stereo_res.depth_meters,
                )
                crops = []
                valid_dets = []
                tracker_obs = []
                min_corridor_obj_m = None
                cos_h = math.cos(odometry.heading_rad)
                sin_h = math.sin(odometry.heading_rad)

                for det in detections:
                    x1, y1, x2, y2 = det.bbox
                    z_fwd, x_right, y_up = stereo_engine.pixel_to_camera_xyz(
                        det.center_uv[0], det.center_uv[1], last_stereo_res.depth_meters, bbox=det.bbox
                    )
                    if det.label in ("car", "truck", "bus", "person", "bicycle", "motorcycle", "bench", "fire hydrant"):
                        if abs(x_right) <= 1.25 and z_fwd < 15.0:
                            if min_corridor_obj_m is None or z_fwd < min_corridor_obj_m:
                                min_corridor_obj_m = z_fwd

                    if z_fwd <= 26.0:
                        pad_x = int((x2 - x1) * 0.15)
                        pad_y = int((y2 - y1) * 0.15)
                        px1 = max(0, x1 - pad_x)
                        py1 = max(0, y1 - pad_y)
                        px2 = min(args.panel_width, x2 + pad_x)
                        py2 = min(args.panel_height, y2 + pad_y)
                        crops.append(img_left[py1:py2, px1:px2])
                        world_x = odometry.x + z_fwd * cos_h + x_right * sin_h
                        world_y = odometry.y + z_fwd * sin_h - x_right * cos_h
                        pca_yaw = perception.estimate_3d_box_orientation_yaw(
                            det.bbox, last_stereo_res.depth_meters, stereo_engine.norm_x, odometry.heading_rad
                        )
                        valid_dets.append((det, z_fwd, x_right, y_up, world_x, world_y))
                        tracker_obs.append((det.label, world_x, world_y, y_up, det.bbox, pca_yaw))

                tracked_objs = object_tracker.step(
                    tracker_obs, odometry.x, odometry.y, odometry.heading_rad, speed_mps, dt=dt * max(1, args.dino_every)
                )

                # Check if any oncoming vehicle is in the adjacent left lane + OpenPilot `leadOne` in ego lane
                oncoming_left = False
                best_lead_dist = None
                best_lead_spd = 0.0
                for (_, z_fwd, x_right, _, _, _), trk_o in zip(valid_dets, tracked_objs):
                    if trk_o.motion_state == "ONCOMING" and -4.8 <= x_right <= -0.8 and z_fwd <= 26.0:
                        oncoming_left = True
                    elif trk_o.motion_state == "MOVING_AHEAD" and abs(x_right) <= 1.25 and z_fwd <= 24.0:
                        if best_lead_dist is None or z_fwd < best_lead_dist:
                            best_lead_dist = z_fwd
                            best_lead_spd = trk_o.speed_mps
                oncoming_in_left_lane = oncoming_left
                lead_one_dist_m = best_lead_dist
                lead_one_speed_mps = best_lead_spd

                new_overlay_boxes = []
                detected_signal_state = ""
                detected_signal_id = -1
                detected_signal_dist = 99.0
                if crops:
                    # Only run DINOv2 on up to 10 closest objects per pass to keep frame time <18ms
                    dino_limit = min(len(crops), 10)
                    embeddings = perception.extract_embeddings(crops[:dino_limit])
                    for idx_d, ((det, z_fwd, x_right, y_up, world_x, world_y), trk_o) in enumerate(zip(valid_dets, tracked_objs)):
                        emb = embeddings[idx_d] if idx_d < len(embeddings) else np.zeros(384, dtype=np.float32)
                        mem_obj, is_new = memory.observe_object(
                            label=det.label,
                            world_x=world_x,
                            world_y=world_y,
                            world_z=y_up,
                            embedding=emb,
                            agent_x=odometry.x,
                            agent_y=odometry.y,
                            bbox=det.bbox,
                            obs_depth_m=z_fwd,
                            motion_state=trk_o.motion_state,
                        )
                        if det.label == "stop sign" and z_fwd <= 15.0 and abs(x_right) <= 6.0:
                            if z_fwd < detected_signal_dist:
                                detected_signal_state = "STOP_SIGN"
                                detected_signal_id = mem_obj.obj_id
                                detected_signal_dist = z_fwd
                        elif det.label == "traffic light" and det.state_tag in ("RED", "YELLOW", "GREEN") and z_fwd <= 17.0 and abs(x_right) <= 5.8 and y_up >= 0.8:
                            if z_fwd < detected_signal_dist:
                                detected_signal_state = f"{det.state_tag}_LIGHT"
                                detected_signal_id = mem_obj.obj_id
                                detected_signal_dist = z_fwd

                        disp_tag = det.state_tag if det.state_tag else (trk_o.motion_state if trk_o.motion_state != "STATIC" else "")
                        new_overlay_boxes.append((det.bbox, mem_obj, z_fwd, is_new, disp_tag))
                cached_overlay_boxes = new_overlay_boxes
                closest_yolo_in_corridor_m = min_corridor_obj_m
                active_signal_state = detected_signal_state
                active_signal_obj_id = detected_signal_id
                active_signal_dist_m = detected_signal_dist

            # =================================================================
            # Step 4: Level 3 Topological Mapper & Explorer Update
            # =================================================================
            with stream_state.lock:
                if stream_state.request_reset_odom:
                    odometry.reset()
                    stream_state.request_reset_odom = False
                if stream_state.request_respawn:
                    spawn_idx = (spawn_idx + 5) % len(spawn_points)
                    vehicle.set_transform(spawn_points[spawn_idx])
                    vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
                    odometry.reset()
                    stream_state.request_respawn = False
                if stream_state.request_toggle_algo:
                    algos = ["circle_dfs", "tremaux", "yamauchi"]
                    memory.algo = algos[(algos.index(memory.algo) + 1) % len(algos)] if memory.algo in algos else "circle_dfs"
                    stream_state.request_toggle_algo = False
                if stream_state.request_return_origin:
                    if memory.current_wp_id is not None and 0 in memory.waypoints:
                        memory.plan_astar_path(memory.current_wp_id, 0)
                        stream_state.mode = "RETURN_ORIGIN"
                        memory.active_branch_bias = "AUTO"
                    stream_state.request_return_origin = False
                if stream_state.request_maneuver:
                    req_m = stream_state.request_maneuver
                    stream_state.request_maneuver = ""
                    if req_m == "TURN_LEFT_90":
                        memory.active_branch_bias = "LEFT"
                        memory.branch_start_yaw_rad = odometry.heading_rad
                        memory.branch_start_dist_m = odometry.distance_m
                    elif req_m == "TURN_RIGHT_90":
                        memory.active_branch_bias = "RIGHT"
                        memory.branch_start_yaw_rad = odometry.heading_rad
                        memory.branch_start_dist_m = odometry.distance_m
                    elif req_m == "U_TURN_180":
                        last_algo_decision = memory.trigger_backtrack_and_purge(
                            odometry.x, odometry.y, odometry.heading_rad, obs_dist_m=5.0, reason="MANUAL_BACKTRACK"
                        )

                mode = stream_state.mode
                paused = stream_state.paused
                man_t = stream_state.manual_throttle
                man_s = stream_state.manual_steer
                man_b = stream_state.manual_brake
                man_rev = stream_state.manual_reverse

            is_safe_lane = (
                last_stereo_res.center_clearance_m > 15.0
                and min(last_stereo_res.left_fender_dist_m, last_stereo_res.right_fender_dist_m) > 5.0
                and not last_stereo_res.road_truly_blocked
            )
            memory.record_safe_trajectory_step(odometry.x, odometry.y, odometry.heading_rad, is_safe_corridor=is_safe_lane)

            # Evaluate Full Red Light / Yellow Light / Stop Sign Compliance
            must_hold_for_signal = False
            in_cleared_zone = any(math.hypot(odometry.x - zx, odometry.y - zy) < 20.0 for zx, zy in cleared_signal_zones)
            if (
                mode == "VISION_EXPLORE"
                and memory.dfs_phase != "BACKTRACK_TO_ANCHOR"
                and memory.active_branch_bias == "AUTO"
                and not in_cleared_zone
                and 3.2 <= active_signal_dist_m <= 14.0
            ):
                if active_signal_state == "STOP_SIGN" and active_signal_obj_id not in cleared_stop_sign_ids:
                    signal_wait_ticks += 1
                    if signal_wait_ticks <= 20:
                        must_hold_for_signal = True
                    else:
                        cleared_stop_sign_ids.add(active_signal_obj_id)
                        cleared_signal_zones.append((odometry.x, odometry.y))
                        signal_wait_ticks = 0
                elif active_signal_state == "RED_LIGHT":
                    # Hold while light is RED (cycles to GREEN in ~4s = 60 ticks; 65-tick cap for static props)
                    signal_wait_ticks += 1
                    if signal_wait_ticks <= 65:
                        must_hold_for_signal = True
                    else:
                        cleared_signal_zones.append((odometry.x, odometry.y))
                        signal_wait_ticks = 0
                elif active_signal_state == "YELLOW_LIGHT":
                    # Yellow light stopping physics: stop if stopping distance <= signal distance
                    d_stop = (speed_mps ** 2) / (2.0 * 3.0)
                    if active_signal_dist_m >= max(3.8, d_stop) and signal_wait_ticks <= 45:
                        signal_wait_ticks += 1
                        must_hold_for_signal = True
                    else:
                        cleared_signal_zones.append((odometry.x, odometry.y))
                        signal_wait_ticks = 0
                elif active_signal_state == "GREEN_LIGHT":
                    cleared_signal_zones.append((odometry.x, odometry.y))
                    signal_wait_ticks = 0

            if mode == "VISION_EXPLORE" and not paused and not must_hold_for_signal and frame_idx > 25:
                if speed_mps < 0.35 and memory.dfs_phase != "BACKTRACK_TO_ANCHOR" and last_stereo_res.speed_state != "YIELD_ONCOMING":
                    stuck_ticks += 1
                else:
                    stuck_ticks = 0

                if (
                    (last_stereo_res.road_truly_blocked and last_stereo_res.center_clearance_m < 4.5)
                    or stuck_ticks >= 25
                ) and memory.dfs_phase != "BACKTRACK_TO_ANCHOR":
                    stuck_ticks = 0
                    last_algo_decision = memory.trigger_backtrack_and_purge(
                        odometry.x,
                        odometry.y,
                        odometry.heading_rad,
                        obs_dist_m=last_stereo_res.center_clearance_m,
                        reason="ROAD_TRULY_BLOCKED",
                    )

            if (
                mode == "VISION_EXPLORE"
                and memory.dfs_phase != "BACKTRACK_TO_ANCHOR"
                and frame_idx % 3 == 0
            ):
                _, decision_str = memory.update_dynamic_branch_bias(
                    odometry.x,
                    odometry.y,
                    odometry.heading_rad,
                    odometry.distance_m,
                    last_stereo_res.open_branches,
                    last_stereo_res.branch_depths_m,
                    left_fender_m=last_stereo_res.left_fender_dist_m,
                    right_fender_m=last_stereo_res.right_fender_dist_m,
                    crosswalk_ahead=last_stereo_res.crosswalk_ahead,
                    road_arrow_dir=last_stereo_res.road_arrow_dir,
                    guides_locked=last_stereo_res.guides_locked,
                )
                last_algo_decision = decision_str

            # =================================================================
            # Step 5: Level 1 Same-Frame PID Speed + Bicycle Steering Control
            # =================================================================
            if paused:
                pid_speed.reset()
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            elif mode == "MANUAL":
                memory.active_branch_bias = "AUTO"
                pid_speed.reset()
                vehicle.apply_control(
                    carla.VehicleControl(throttle=man_t, steer=man_s, brake=man_b, reverse=man_rev)
                )
            elif must_hold_for_signal:
                pid_speed.reset()
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.85, reverse=False))
            elif memory.dfs_phase == "BACKTRACK_TO_ANCHOR":
                pid_speed.reset()
                still_bt, rev_t, rev_s, rev_b, bt_msg = memory.step_backtrack_control(
                    odometry.x,
                    odometry.y,
                    odometry.heading_rad,
                    last_stereo_res.center_clearance_m,
                    last_stereo_res.left_clearance_m,
                    last_stereo_res.right_clearance_m,
                    rear_obs_dist_m=rear_obs_dist,
                )
                last_algo_decision = bt_msg
                if still_bt:
                    vehicle.apply_control(carla.VehicleControl(throttle=rev_t, steer=rev_s, brake=rev_b, reverse=True))
                else:
                    vehicle.apply_control(carla.VehicleControl(throttle=0.30, steer=0.0, brake=0.0, reverse=False))
            elif mode == "RETURN_ORIGIN" and len(memory.active_astar_path) >= 2:
                while len(memory.active_astar_path) >= 2:
                    wp_id_0 = memory.active_astar_path[0]
                    if wp_id_0 not in memory.waypoints:
                        memory.active_astar_path.pop(0)
                        continue
                    wp_cand = memory.waypoints[wp_id_0]
                    if math.hypot(wp_cand.x - odometry.x, wp_cand.y - odometry.y) < 4.2 and len(memory.active_astar_path) > 2:
                        memory.active_astar_path.pop(0)
                    else:
                        break
                next_wp_id = memory.active_astar_path[1] if len(memory.active_astar_path) >= 2 else memory.active_astar_path[0]
                if next_wp_id in memory.waypoints:
                    target_wp = memory.waypoints[next_wp_id]
                    dx = target_wp.x - odometry.x
                    dy = target_wp.y - odometry.y
                    dist_to_wp = math.hypot(dx, dy)
                    if dist_to_wp < 3.8:
                        memory.active_astar_path.pop(0)
                        if len(memory.active_astar_path) < 2 and mode == "RETURN_ORIGIN":
                            with stream_state.lock:
                                stream_state.mode = "VISION_EXPLORE"
                            memory.active_astar_path = []
                    desired_yaw = math.atan2(dy, dx)
                    angle_diff = (desired_yaw - odometry.heading_rad + math.pi) % (2.0 * math.pi) - math.pi
                    astar_steer = float(np.clip(-angle_diff * 0.75 + 0.35 * last_stereo_res.lane_steer_corr, -0.48, 0.48))
                    pid_t, pid_b = pid_speed.step(3.8, speed_mps, dt, imu_pitch_rad=imu_pitch)
                    vehicle.apply_control(carla.VehicleControl(throttle=pid_t, steer=astar_steer, brake=pid_b, reverse=False))
                else:
                    memory.active_astar_path = []
                    vehicle.apply_control(carla.VehicleControl(throttle=0.28, steer=0.0, brake=0.0, reverse=False))
            else:
                yaw_damp = float(np.clip(0.18 * yaw_rate_rad_s, -0.20, +0.20))
                if memory.active_branch_bias in ("LEFT", "RIGHT"):
                    target_steer = float(np.clip(last_stereo_res.recommended_steer + 0.35 * yaw_damp, -0.54, +0.54))
                    step_s = float(np.clip(target_steer - smooth_visual_steer, -0.09, +0.09))
                else:
                    target_steer = float(np.clip(last_stereo_res.recommended_steer + yaw_damp, -0.50, +0.50))
                    step_s = float(np.clip(target_steer - smooth_visual_steer, -0.05, +0.05))
                smooth_visual_steer += step_s

                # OpenPilot `leadOne` Adaptive Cruise Control (ACC) longitudinal speed modulation
                eff_target_speed = last_stereo_res.target_speed_mps
                if lead_one_dist_m is not None and last_stereo_res.speed_state != "OVERTAKE":
                    d_desired = 5.5 + 1.6 * speed_mps
                    v_acc = max(0.0, lead_one_speed_mps + 0.45 * (lead_one_dist_m - d_desired))
                    eff_target_speed = min(eff_target_speed, v_acc)

                pid_t, pid_b = pid_speed.step(
                    eff_target_speed, speed_mps, dt, imu_pitch_rad=imu_pitch
                )
                vehicle.apply_control(
                    carla.VehicleControl(
                        throttle=pid_t,
                        steer=smooth_visual_steer,
                        brake=max(pid_b, last_stereo_res.recommended_brake),
                        reverse=False,
                    )
                )

            # =================================================================
            # Step 6: Render the 4 Surveillance Panels
            # =================================================================
            left_annotated = img_left.copy()
            stereo_engine.draw_vehicle_footprint(
                left_annotated,
                last_stereo_res.left_fender_dist_m,
                last_stereo_res.right_fender_dist_m,
                last_stereo_res.center_clearance_m,
            )
            for bbox, mem_obj, dist_m, is_new, state_tag in cached_overlay_boxes:
                x1, y1, x2, y2 = bbox
                if state_tag in ("RED", "STOP", "ONCOMING", "3D_HAZARD"):
                    box_col = (60, 60, 255)
                elif state_tag in ("YELLOW", "CROSSING", "MOVING_AHEAD"):
                    box_col = (0, 215, 255)
                elif not is_new:
                    box_col = (0, 255, 140)
                else:
                    box_col = (0, 200, 255)
                cv2.rectangle(left_annotated, (x1, y1), (x2, y2), box_col, 2)
                state_suffix = f" [{state_tag}]" if state_tag else ""
                tag = f"#{mem_obj.obj_id} {mem_obj.label}{state_suffix} {dist_m:.1f}m"
                cv2.rectangle(left_annotated, (x1, max(0, y1 - 20)), (min(args.panel_width - 1, x1 + len(tag) * 8 + 6), y1), box_col, -1)
                cv2.putText(left_annotated, tag, (x1 + 3, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 10), 1, cv2.LINE_AA)

            if must_hold_for_signal:
                cv2.rectangle(left_annotated, (105, 62), (535, 94), (20, 20, 200), -1)
                cv2.putText(
                    left_annotated,
                    f"TRAFFIC RULE: HOLDING FOR {active_signal_state} ({active_signal_dist_m:.1f}m)",
                    (118, 83),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            p1 = _draw_panel_label(
                left_annotated,
                "1. LEFT EYE: YOLO11 + 3D OCCUPANCY + TRACKING + DINOV2",
                f"{obs_text} | Static Landmarks: {len(memory.objects)} (Fused: {memory.fused_updates})",
                border_color=(80, 230, 120),
            )

            # Panel 2: Stereo Depth Map + PiP of Raw Right Eye
            stereo_vis = last_stereo_res.depth_colormap.copy()
            pip_w, pip_h = int(args.panel_width * 0.30), int(args.panel_height * 0.30)
            pip_r = cv2.resize(img_right, (pip_w, pip_h))
            stereo_vis[60:60 + pip_h, args.panel_width - pip_w - 8:args.panel_width - 8] = pip_r
            cv2.rectangle(stereo_vis, (args.panel_width - pip_w - 8, 60), (args.panel_width - 8, 60 + pip_h), (255, 255, 255), 1)
            cv2.putText(stereo_vis, "Raw Right Eye", (args.panel_width - pip_w - 2, 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

            p2 = _draw_panel_label(
                stereo_vis,
                "2. IMU-LEVELED STEREO DEPTH & 2ND-ORDER BEV CURVE TRACKER",
                f"[{last_stereo_res.speed_state}] {last_stereo_res.status_reason}",
                border_color=(0, 215, 255) if not last_stereo_res.recommend_reverse else (50, 70, 255),
            )

            # Panel 3: 3rd-Person Chase Camera + Rear Backup Camera PiP
            chase_vis = img_chase.copy()
            pip_rear = cv2.resize(img_rear, (pip_w, pip_h))
            chase_vis[60:60 + pip_h, args.panel_width - pip_w - 8:args.panel_width - 8] = pip_rear
            rear_col = (50, 70, 255) if (rear_obs_dist is not None and rear_obs_dist < 3.5) else (180, 230, 255)
            cv2.rectangle(chase_vis, (args.panel_width - pip_w - 8, 60), (args.panel_width - pip_w - 8 + pip_w, 60 + pip_h), rear_col, 2)
            rear_lbl = f"Rear Cam ({rear_obs_dist:.1f}m)" if rear_obs_dist is not None else "Rear Cam (CLEAR)"
            cv2.putText(chase_vis, rear_lbl, (args.panel_width - pip_w - 2, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, rear_col, 1, cv2.LINE_AA)

            p3 = _draw_panel_label(
                chase_vis,
                f"3. SURVEILLANCE CHASE + REAR BACKUP CAM [{mode}]",
                f"Steps: {odometry.total_steps} ({odometry.distance_m:.1f}m) | Speed: {speed_mps * 3.6:.1f} km/h | Pitch: {math.degrees(imu_pitch):+.1f} deg | Steer: {smooth_visual_steer:+.2f}",
                border_color=(255, 190, 60),
            )

            # Panel 4: Live D-SPTM Topological Map + Bird's-Eye PiP
            map_panel = memory.render_map_panel(
                width=args.panel_width,
                height=args.panel_height,
                agent_x=odometry.x,
                agent_y=odometry.y,
                agent_yaw_rad=odometry.heading_rad,
                bird_eye_bgr=img_bird,
            )
            unvisited_frontiers = memory.count_unvisited_branches()
            border_openings = memory.count_border_openings()
            p4 = _draw_panel_label(
                map_panel,
                f"4. D-SPTM PERSISTENT MAP [{memory.algo.upper()}] (Tier {memory.circle_tier}: R={memory.current_radius_m:.0f}m)",
                f"Open Inside: {unvisited_frontiers} | Portals: {border_openings} | Loops: {memory.loop_closures} | {last_algo_decision}",
                border_color=(210, 130, 255),
            )

            top_row = np.hstack((p1, p2))
            bottom_row = np.hstack((p3, p4))
            quad_frame = np.vstack((top_row, bottom_row))

            if args.live:
                ok, enc = cv2.imencode(".jpg", quad_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    stream_state.update_frame(
                        enc.tobytes(),
                        {
                            "frame": frame_idx,
                            "map": carla_map.name.split("/")[-1],
                            "steps": odometry.total_steps,
                            "distance_m": odometry.distance_m,
                            "x": odometry.x,
                            "y": odometry.y,
                            "yaw_deg": odometry.heading_deg,
                            "speed_kmh": speed_mps * 3.6,
                            "obstruction": obs_text,
                            "stereo_status": last_stereo_res.status_reason,
                            "waypoints_count": len(memory.waypoints),
                            "objects_count": len(memory.objects),
                            "fused_count": memory.fused_updates,
                            "loop_closures": memory.loop_closures,
                            "mode": mode,
                            "algo": memory.algo,
                            "paused": paused,
                        },
                    )

            if (not continuous_live or frame_idx <= 2700) and video_writer is not None:
                video_writer.write(quad_frame)

            if frame_idx == 1 or frame_idx % 15 == 0 or frame_idx == total_frames:
                cv2.imwrite(snapshot_path, quad_frame)

            if frame_idx % args.fps == 0 or frame_idx == total_frames:
                print(
                    f"        Frame {frame_idx:04d} | {mode:14s} | "
                    f"Steps: {odometry.total_steps:4d} ({odometry.distance_m:5.1f}m) | "
                    f"WPs: {len(memory.waypoints):2d} | Objs: {len(memory.objects):2d} (Fused:{memory.fused_updates:3d}) | "
                    f"{last_stereo_res.status_reason}"
                )

    except KeyboardInterrupt:
        print("\n  Stopped by user (Ctrl+C).")

    finally:
        print("  Cleaning up spawned CARLA sensors and vehicles ...")
        if video_writer is not None:
            video_writer.release()
        if http_server is not None:
            http_server.shutdown()
        for s in spawned_sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        for v in spawned_vehicles:
            try:
                v.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass

        print("=" * 72)
        print("  SUCCESS! Full VNAV Agent outputs saved:")
        print(f"    - Latest Quad Snapshot: {snapshot_path}")
        print(f"    - Full Quad Video:      {video_path}")
        print(f"    - SQLite Cold-Tier DB:  {sqlite_path}")
        print("=" * 72)


if __name__ == "__main__":
    main()
