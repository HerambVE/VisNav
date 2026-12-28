#!/usr/bin/env python3
"""Object detection, tracking and visual embeddings.

Runs pretrained YOLO11n on the full frame plus a 2x horizon crop, smooths boxes with
a two-stage matcher inspired by ByteTrack, estimates object velocity with a
fixed-gain constant-velocity tracker, and extracts DINOv2 embeddings for landmarks.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torchvision.transforms as T


@dataclass
class DetectedObject2D:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) smoothed by TwoStageBBoxSmoother
    center_uv: Tuple[float, float]   # (u, v)
    state_tag: str = ""              # "RED", "YELLOW", "GREEN" for traffic light; "STOP" for stop sign
    is_3d_anomaly: bool = False      # True when detected by class-agnostic 3D voxel clustering
    track_2d_id: int = 0             # 2D track ID


@dataclass
class TrackedDynamicObject:
    track_id: int
    label: str
    x: float
    y: float
    z: float
    vx: float
    vy: float
    speed_mps: float
    heading_rad: float
    motion_state: str                # "PARKED", "MOVING_AHEAD", "ONCOMING", "CROSSING", "STATIC"
    ttc_s: float                     # Time-to-collision in seconds (99.0 if not on collision course)
    age_frames: int = 1
    missed_frames: int = 0
    last_bbox: Optional[Tuple[int, int, int, int]] = None


def _bbox_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return float(inter) / float(areaA + areaB - inter)


class TwoStageBBoxSmoother:
    """
    Two-stage matching inspired by ByteTrack, with box smoothing:
      - Stage 1: Matches high-confidence detections (`conf >= high_thresh`) to active 2D tracks.
      - Stage 2: Recovers temporarily occluded or distant low-confidence detections (`low_thresh <= conf < high_thresh`)
        by matching them to established tracks (`age >= 2`).
      - Smooths bounding boxes `(x1, y1, x2, y2)` with exponential moving average (`ema_alpha = 0.68`)
        so 3D stereo depth sampling never jitters on box edges.
      - Holds traffic-light state tags (`RED`, `YELLOW`, `GREEN`) across up to 3 frames of glare/flicker.
    """

    def __init__(
        self,
        high_thresh: float = 0.30,
        low_thresh: float = 0.18,
        ema_alpha: float = 0.68,
        max_missed: int = 4,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.ema_alpha = ema_alpha
        self.max_missed = max_missed
        self.tracks: Dict[int, Dict] = {}
        self._next_id = 1

    def update(self, raw_dets: List[DetectedObject2D], width: int, height: int) -> List[DetectedObject2D]:
        # Predict 2D track boxes forward by their 2D pixel velocity
        for trk in self.tracks.values():
            vx, vy = trk["vx"], trk["vy"]
            b = trk["bbox"]
            trk["bbox"] = (
                int(np.clip(b[0] + vx, 0, width - 2)),
                int(np.clip(b[1] + vy, 0, height - 2)),
                int(np.clip(b[2] + vx, 1, width)),
                int(np.clip(b[3] + vy, 1, height)),
            )
            trk["missed"] += 1

        high_dets = [d for d in raw_dets if d.confidence >= self.high_thresh or d.is_3d_anomaly]
        low_dets = [d for d in raw_dets if self.low_thresh <= d.confidence < self.high_thresh and not d.is_3d_anomaly]

        used_tracks = set()
        output_dets: List[DetectedObject2D] = []

        def _match_and_smooth(det: DetectedObject2D, min_iou: float, require_mature: bool = False) -> Optional[DetectedObject2D]:
            best_tid = None
            best_score = min_iou
            cx_d = 0.5 * (det.bbox[0] + det.bbox[2])
            cy_d = 0.5 * (det.bbox[1] + det.bbox[3])
            diag_d = max(18.0, math.hypot(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]))

            for tid, trk in self.tracks.items():
                if tid in used_tracks or trk["label"] != det.label:
                    continue
                if require_mature and trk["age"] < 2:
                    continue
                iou = _bbox_iou(det.bbox, trk["bbox"])
                cx_t = 0.5 * (trk["bbox"][0] + trk["bbox"][2])
                cy_t = 0.5 * (trk["bbox"][1] + trk["bbox"][3])
                center_dist = math.hypot(cx_d - cx_t, cy_d - cy_t)
                prox_score = max(0.0, 1.0 - center_dist / (diag_d * 1.15)) * 0.45
                score = max(iou, prox_score)
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is not None:
                trk = self.tracks[best_tid]
                used_tracks.add(best_tid)
                old_b = trk["bbox"]
                a = self.ema_alpha
                sx1 = int(round(a * det.bbox[0] + (1.0 - a) * old_b[0]))
                sy1 = int(round(a * det.bbox[1] + (1.0 - a) * old_b[1]))
                sx2 = max(sx1 + 2, int(round(a * det.bbox[2] + (1.0 - a) * old_b[2])))
                sy2 = max(sy1 + 2, int(round(a * det.bbox[3] + (1.0 - a) * old_b[3])))

                cx_new = 0.5 * (sx1 + sx2)
                cy_new = 0.5 * (sy1 + sy2)
                cx_old = 0.5 * (old_b[0] + old_b[2])
                cy_old = 0.5 * (old_b[1] + old_b[3])
                trk["vx"] = 0.65 * trk["vx"] + 0.35 * (cx_new - cx_old)
                trk["vy"] = 0.65 * trk["vy"] + 0.35 * (cy_new - cy_old)
                trk["bbox"] = (sx1, sy1, sx2, sy2)
                trk["age"] += 1
                trk["missed"] = 0

                if det.state_tag:
                    trk["state_tag"] = det.state_tag
                    trk["tag_hold"] = 3
                elif trk["tag_hold"] > 0:
                    trk["tag_hold"] -= 1
                else:
                    trk["state_tag"] = ""

                return DetectedObject2D(
                    label=det.label,
                    confidence=det.confidence,
                    bbox=(sx1, sy1, sx2, sy2),
                    center_uv=(cx_new, cy_new),
                    state_tag=trk["state_tag"],
                    is_3d_anomaly=det.is_3d_anomaly,
                    track_2d_id=best_tid,
                )
            return None

        # Stage 1: Associate high-confidence detections
        for det in high_dets:
            smoothed = _match_and_smooth(det, min_iou=0.20, require_mature=False)
            if smoothed is not None:
                output_dets.append(smoothed)
            else:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = {
                    "id": tid,
                    "label": det.label,
                    "bbox": det.bbox,
                    "vx": 0.0,
                    "vy": 0.0,
                    "state_tag": det.state_tag,
                    "tag_hold": 3 if det.state_tag else 0,
                    "age": 1,
                    "missed": 0,
                }
                used_tracks.add(tid)
                output_dets.append(
                    DetectedObject2D(
                        label=det.label,
                        confidence=det.confidence,
                        bbox=det.bbox,
                        center_uv=det.center_uv,
                        state_tag=det.state_tag,
                        is_3d_anomaly=det.is_3d_anomaly,
                        track_2d_id=tid,
                    )
                )

        # Stage 2 (low-confidence recovery): Match remaining mature tracks with low-conf detections
        for det in low_dets:
            recovered = _match_and_smooth(det, min_iou=0.28, require_mature=True)
            if recovered is not None:
                output_dets.append(recovered)

        stale = [tid for tid, trk in self.tracks.items() if trk["missed"] > self.max_missed]
        for tid in stale:
            self.tracks.pop(tid, None)

        return output_dets


class ConstantVelocityTracker:
    """
    Fixed-gain constant-velocity tracker ([x, y, vx, vy]) in metric world coordinates.
    Separates moving vehicles/pedestrians from parked/static objects and estimates
    3D velocity, heading orientation, motion state, and Time-To-Collision (TTC).
    """

    DYNAMIC_CLASSES = {"car", "truck", "bus", "person", "bicycle", "motorcycle"}

    def __init__(self, dt: float = 1.0 / 15.0, max_missed: int = 8, gate_dist_m: float = 3.8):
        self.dt = dt
        self.max_missed = max_missed
        self.gate_dist_m = gate_dist_m
        self.tracks: Dict[int, Dict] = {}
        self._next_id = 1

    def step(
        self,
        observations: List[Tuple[str, float, float, float, Tuple[int, int, int, int], float]],
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        ego_speed_mps: float,
        dt: Optional[float] = None,
    ) -> List[TrackedDynamicObject]:
        step_dt = float(dt) if (dt is not None and dt > 1e-4) else self.dt

        for trk in self.tracks.values():
            trk["x"] += trk["vx"] * step_dt
            trk["y"] += trk["vy"] * step_dt
            trk["missed"] += 1

        matched_results: List[TrackedDynamicObject] = []
        used_track_ids = set()

        cos_e = math.cos(ego_yaw_rad)
        sin_e = math.sin(ego_yaw_rad)
        ego_vx = ego_speed_mps * cos_e
        ego_vy = ego_speed_mps * sin_e

        for label, wx, wy, wz, bbox, pca_yaw in observations:
            if label not in self.DYNAMIC_CLASSES:
                matched_results.append(
                    TrackedDynamicObject(
                        track_id=0,
                        label=label,
                        x=wx,
                        y=wy,
                        z=wz,
                        vx=0.0,
                        vy=0.0,
                        speed_mps=0.0,
                        heading_rad=pca_yaw,
                        motion_state="STATIC",
                        ttc_s=99.0,
                        age_frames=1,
                        missed_frames=0,
                        last_bbox=bbox,
                    )
                )
                continue

            best_tid = None
            best_d = self.gate_dist_m
            for tid, trk in self.tracks.items():
                if tid in used_track_ids or trk["label"] != label:
                    continue
                d = math.hypot(wx - trk["x"], wy - trk["y"])
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid is not None:
                trk = self.tracks[best_tid]
                used_track_ids.add(best_tid)
                rx = wx - trk["x"]
                ry = wy - trk["y"]
                alpha_p = 0.55
                beta_v = 0.28 / max(0.03, step_dt)
                trk["x"] += alpha_p * rx
                trk["y"] += alpha_p * ry
                trk["z"] = 0.7 * trk["z"] + 0.3 * wz
                trk["vx"] = 0.72 * trk["vx"] + 0.28 * (trk["vx"] + beta_v * rx * 0.15)
                trk["vy"] = 0.72 * trk["vy"] + 0.28 * (trk["vy"] + beta_v * ry * 0.15)
                trk["age"] += 1
                trk["missed"] = 0
                trk["bbox"] = bbox
            else:
                best_tid = self._next_id
                self._next_id += 1
                trk = {
                    "id": best_tid,
                    "label": label,
                    "x": wx,
                    "y": wy,
                    "z": wz,
                    "vx": 0.0,
                    "vy": 0.0,
                    "pca_yaw": pca_yaw,
                    "age": 1,
                    "missed": 0,
                    "bbox": bbox,
                }
                self.tracks[best_tid] = trk
                used_track_ids.add(best_tid)

            spd = math.hypot(trk["vx"], trk["vy"])
            if spd > 0.55 and trk["age"] >= 2:
                heading = math.atan2(trk["vy"], trk["vx"])
            else:
                heading = pca_yaw

            if spd < 0.50 or trk["age"] < 2:
                motion_state = "PARKED"
            else:
                v_fwd = trk["vx"] * cos_e + trk["vy"] * sin_e
                v_lat = -trk["vx"] * sin_e + trk["vy"] * cos_e
                if abs(v_lat) > max(0.85, abs(v_fwd) * 0.9):
                    motion_state = "CROSSING"
                elif v_fwd < -0.60:
                    motion_state = "ONCOMING"
                else:
                    motion_state = "MOVING_AHEAD"

            dx_rel = trk["x"] - ego_x
            dy_rel = trk["y"] - ego_y
            dist_rel = math.hypot(dx_rel, dy_rel)
            rvx = trk["vx"] - ego_vx
            rvy = trk["vy"] - ego_vy
            closing_speed = -(dx_rel * rvx + dy_rel * rvy) / max(0.5, dist_rel)
            ttc_s = (dist_rel / closing_speed) if closing_speed > 0.35 else 99.0

            matched_results.append(
                TrackedDynamicObject(
                    track_id=best_tid,
                    label=label,
                    x=trk["x"],
                    y=trk["y"],
                    z=trk["z"],
                    vx=trk["vx"],
                    vy=trk["vy"],
                    speed_mps=spd,
                    heading_rad=heading,
                    motion_state=motion_state,
                    ttc_s=float(np.clip(ttc_s, 0.1, 99.0)),
                    age_frames=trk["age"],
                    missed_frames=0,
                    last_bbox=bbox,
                )
            )

        stale_ids = [tid for tid, trk in self.tracks.items() if trk["missed"] > self.max_missed]
        for tid in stale_ids:
            self.tracks.pop(tid, None)

        return matched_results


class DinoV2PerceptionPipeline:
    TELEPHOTO_CLASSES = {"traffic light", "stop sign", "person", "bicycle", "motorcycle", "car", "truck", "bus"}

    def __init__(self, yolo_weights: str = "yolo11n.pt", conf_thresh: float = 0.30, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"        + Loading YOLO ({yolo_weights}) + horizon crop + box smoother on [{self.device}] ...")
        from ultralytics import YOLO
        self.yolo = YOLO(yolo_weights)
        self.conf_thresh = conf_thresh
        self.names = self.yolo.names
        self.bbox_smoother = TwoStageBBoxSmoother(high_thresh=conf_thresh, low_thresh=0.18, ema_alpha=0.68)

        print(f"        + Loading DINOv2 (dinov2_vits14, 384-dim) on [{self.device}] ...")
        self.dino = self._load_dinov2()
        self.dino.eval()
        self.dino.to(self.device)

        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_dinov2(self):
        try:
            import timm
            model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
            return model
        except Exception:
            return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

    @staticmethod
    def _classify_traffic_light_crop(crop_bgr: np.ndarray) -> str:
        """
        Classifies both VERTICAL (height >= width) and HORIZONTAL (width > height) traffic lights
        into RED, YELLOW, GREEN, or "" using active-lamp HSV luminance.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return ""
        ch, cw = crop_bgr.shape[:2]
        if ch < 8 or cw < 5:
            return ""

        ix1 = int(cw * 0.12)
        ix2 = max(ix1 + 2, int(cw * 0.88))
        iy1 = int(ch * 0.08)
        iy2 = max(iy1 + 2, int(ch * 0.92))
        inner = crop_bgr[iy1:iy2, ix1:ix2]
        ih, iw = inner.shape[:2]
        if ih < 4 or iw < 4:
            return ""

        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        h_c = hsv[:, :, 0]
        s_c = hsv[:, :, 1]
        v_c = hsv[:, :, 2]

        red_mask = ((h_c <= 12) | (h_c >= 165)) & (s_c > 80) & (v_c > 150)
        yellow_mask = (h_c >= 13) & (h_c <= 36) & (s_c > 80) & (v_c > 150)
        green_mask = (h_c >= 38) & (h_c <= 98) & (s_c > 65) & (v_c > 140)

        if ih >= iw * 0.95:
            s1 = slice(0, max(1, int(ih * 0.55)))
            s2 = slice(int(ih * 0.25), max(2, int(ih * 0.75)))
            s3 = slice(int(ih * 0.45), ih)
            red_score = float(np.mean(red_mask[s1, :])) * 1.25 + float(np.mean(red_mask)) * 0.5
            yellow_score = float(np.mean(yellow_mask[s2, :])) * 1.25 + float(np.mean(yellow_mask)) * 0.5
            green_score = float(np.mean(green_mask[s3, :])) * 1.25 + float(np.mean(green_mask)) * 0.5
        else:
            s1 = slice(0, max(1, int(iw * 0.55)))
            s2 = slice(int(iw * 0.25), max(2, int(iw * 0.75)))
            s3 = slice(int(iw * 0.45), iw)
            red_score = float(np.mean(red_mask[:, s1])) * 1.25 + float(np.mean(red_mask)) * 0.5
            yellow_score = float(np.mean(yellow_mask[:, s2])) * 1.25 + float(np.mean(yellow_mask)) * 0.5
            green_score = float(np.mean(green_mask[:, s3])) * 1.25 + float(np.mean(green_mask)) * 0.5

        best_state, best_val = max(
            (("RED", red_score), ("YELLOW", yellow_score), ("GREEN", green_score)),
            key=lambda kv: kv[1],
        )
        if best_val < 0.022:
            return ""
        return best_state

    @staticmethod
    def estimate_3d_box_orientation_yaw(
        bbox: Tuple[int, int, int, int],
        depth_m: np.ndarray,
        norm_x: np.ndarray,
        agent_yaw_rad: float,
    ) -> float:
        h, w = depth_m.shape
        x1, y1, x2, y2 = bbox
        cy1 = max(0, min(h - 1, int(y1 + (y2 - y1) * 0.25)))
        cy2 = max(cy1 + 2, min(h, int(y2 - (y2 - y1) * 0.15)))
        cx1 = max(0, min(w - 1, int(x1 + (x2 - x1) * 0.12)))
        cx2 = max(cx1 + 2, min(w, int(x2 - (x2 - x1) * 0.12)))

        z_patch = depth_m[cy1:cy2, cx1:cx2]
        nx_patch = norm_x[cy1:cy2, cx1:cx2]
        if z_patch.size < 16:
            return agent_yaw_rad

        med_z = float(np.median(z_patch))
        inliers = np.abs(z_patch - med_z) < 2.2
        if int(np.sum(inliers)) < 12:
            return agent_yaw_rad

        zs = z_patch[inliers]
        xs = nx_patch[inliers] * zs
        pts = np.stack([zs - np.mean(zs), xs - np.mean(xs)], axis=1)
        cov = np.cov(pts, rowvar=False)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            return agent_yaw_rad

        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        local_yaw = math.atan2(-float(principal[1]), float(principal[0]))
        return (agent_yaw_rad + local_yaw + math.pi) % (2.0 * math.pi) - math.pi

    def detect_objects(
        self,
        frame_bgr: np.ndarray,
        max_objects: int = 32,
        obstacle_3d_mask: Optional[np.ndarray] = None,
        depth_m: Optional[np.ndarray] = None,
    ) -> List[DetectedObject2D]:
        """
        Full-frame plus horizon-crop detection:
          1. Extracts a 2.0x center-horizon telephoto crop (`[0.16*h..0.56*h, 0.25*w..0.75*w]`)
             and runs a single 2-image CUDA batch `[frame_bgr, tele_bgr]` through YOLO11n.
          2. Merges full-frame and horizon-telephoto detections via class-aware NMS.
          3. Smooths bounding boxes and recovers low-confidence tracks via `TwoStageBBoxSmoother`.
          4. Fuses class-agnostic 3D point-cloud obstacle clusters (`road_hazard`).
        """
        h, w = frame_bgr.shape[:2]

        # 1. Centre-horizon crop (2.0x zoom on distant signals/obstacles)
        tx1, tx2 = int(w * 0.25), int(w * 0.75)
        ty1, ty2 = int(h * 0.16), int(h * 0.56)
        tele_crop = frame_bgr[ty1:ty2, tx1:tx2]
        tele_resized = cv2.resize(tele_crop, (w, h), interpolation=cv2.INTER_LINEAR)
        scale_x = float(tx2 - tx1) / float(w)
        scale_y = float(ty2 - ty1) / float(h)

        results = self.yolo.predict(
            source=[frame_bgr, tele_resized],
            conf=0.18,
            device=self.device,
            verbose=False,
        )

        raw_candidates: List[DetectedObject2D] = []

        # Parse full-frame detections (results[0])
        if results and len(results) >= 1 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(min(len(boxes), max_objects)):
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                x1 = max(0, min(w - 1, int(xyxy[0])))
                y1 = max(0, min(h - 1, int(xyxy[1])))
                x2 = max(x1 + 1, min(w, int(xyxy[2])))
                y2 = max(y1 + 1, min(h, int(xyxy[3])))
                if (x2 - x1) < 7 or (y2 - y1) < 7:
                    continue

                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                label = self.names.get(cls_id, f"class_{cls_id}")
                state_tag = ""
                if label == "traffic light":
                    state_tag = self._classify_traffic_light_crop(frame_bgr[y1:y2, x1:x2])
                elif label == "stop sign":
                    state_tag = "STOP"

                raw_candidates.append(
                    DetectedObject2D(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        center_uv=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                        state_tag=state_tag,
                        is_3d_anomaly=False,
                    )
                )

        # Parse horizon-crop detections (results[1]) and merge via Class-Aware NMS
        if results and len(results) >= 2 and results[1].boxes is not None:
            t_boxes = results[1].boxes
            for i in range(min(len(t_boxes), 16)):
                cls_id = int(t_boxes.cls[i].item())
                label = self.names.get(cls_id, f"class_{cls_id}")
                if label not in self.TELEPHOTO_CLASSES:
                    continue
                conf = float(t_boxes.conf[i].item())
                xyxy_t = t_boxes.xyxy[i].cpu().numpy()
                # Ignore boxes touching the very bottom border of the telephoto slice (cut-off close cars)
                if xyxy_t[3] >= h * 0.96:
                    continue

                # Classify traffic light on the 2x upscaled telephoto image for crisp distant lamp state
                tx1_c = max(0, min(w - 1, int(xyxy_t[0])))
                ty1_c = max(0, min(h - 1, int(xyxy_t[1])))
                tx2_c = max(tx1_c + 1, min(w, int(xyxy_t[2])))
                ty2_c = max(ty1_c + 1, min(h, int(xyxy_t[3])))

                # Map back to full-frame coordinates
                fx1 = max(0, min(w - 1, int(round(tx1 + xyxy_t[0] * scale_x))))
                fy1 = max(0, min(h - 1, int(round(ty1 + xyxy_t[1] * scale_y))))
                fx2 = max(fx1 + 1, min(w, int(round(tx1 + xyxy_t[2] * scale_x))))
                fy2 = max(fy1 + 1, min(h, int(round(ty1 + xyxy_t[3] * scale_y))))
                if (fx2 - fx1) < 6 or (fy2 - fy1) < 6:
                    continue

                state_tag = ""
                if label == "traffic light":
                    state_tag = self._classify_traffic_light_crop(tele_resized[ty1_c:ty2_c, tx1_c:tx2_c])
                elif label == "stop sign":
                    state_tag = "STOP"

                # Merge with existing full-frame candidates via IoU
                merged = False
                for existing in raw_candidates:
                    if existing.label == label and _bbox_iou(existing.bbox, (fx1, fy1, fx2, fy2)) > 0.35:
                        if state_tag and not existing.state_tag:
                            existing.state_tag = state_tag
                        existing.confidence = max(existing.confidence, conf)
                        merged = True
                        break
                if not merged and conf >= 0.26:
                    raw_candidates.append(
                        DetectedObject2D(
                            label=label,
                            confidence=conf,
                            bbox=(fx1, fy1, fx2, fy2),
                            center_uv=(0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)),
                            state_tag=state_tag,
                            is_3d_anomaly=False,
                        )
                    )

        # 2. Run two-stage association + Temporal BBox EMA Smoother
        detections = self.bbox_smoother.update(raw_candidates, w, h)
        if len(detections) > max_objects:
            detections = sorted(detections, key=lambda d: d.confidence, reverse=True)[:max_objects]

        # 3. Class-Agnostic 3D Point-Cloud Hazard Detector (catches cones, bollards, barriers, debris)
        if obstacle_3d_mask is not None and depth_m is not None and len(detections) < max_objects:
            roi_mask = np.zeros_like(obstacle_3d_mask, dtype=np.uint8)
            r1, r2 = int(h * 0.46), int(h * 0.82)
            c1, c2 = int(w * 0.18), int(w * 0.82)
            roi_mask[r1:r2, c1:c2] = (obstacle_3d_mask[r1:r2, c1:c2] & (depth_m[r1:r2, c1:c2] < 14.0)).astype(np.uint8)
            kernel = np.ones((5, 5), np.uint8)
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)
            num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(roi_mask, connectivity=8)

            for lbl_idx in range(1, num_lbl):
                if len(detections) >= max_objects:
                    break
                bx, by, bw, bh, area = stats[lbl_idx]
                if area < 140 or bw < 12 or bh < 14 or bw > int(w * 0.45):
                    continue
                x1, y1, x2, y2 = int(bx), int(by), int(bx + bw), int(by + bh)
                overlaps_yolo = False
                for d in detections:
                    ox = max(0, min(x2, d.bbox[2]) - max(x1, d.bbox[0]))
                    oy = max(0, min(y2, d.bbox[3]) - max(y1, d.bbox[1]))
                    if (ox * oy) > 0.25 * (bw * bh):
                        overlaps_yolo = True
                        break
                if not overlaps_yolo:
                    detections.append(
                        DetectedObject2D(
                            label="road_hazard",
                            confidence=0.75,
                            bbox=(x1, y1, x2, y2),
                            center_uv=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                            state_tag="3D_HAZARD",
                            is_3d_anomaly=True,
                        )
                    )

        return detections

    @torch.no_grad()
    def extract_embeddings(self, crops_bgr: List[np.ndarray]) -> List[np.ndarray]:
        if not crops_bgr:
            return []

        tensors = []
        for crop in crops_bgr:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensors.append(self.preprocess(rgb))

        batch = torch.stack(tensors, dim=0).to(self.device)
        feats = self.dino(batch)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        arr = feats.cpu().numpy().astype(np.float32)
        return [arr[i] for i in range(arr.shape[0])]

    @torch.no_grad()
    def extract_scene_embedding(self, frame_bgr: np.ndarray) -> np.ndarray:
        vecs = self.extract_embeddings([frame_bgr])
        return vecs[0]
