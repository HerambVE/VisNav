#!/usr/bin/env python3
"""Persistent spatial memory and exploration.

Stores waypoints, junction branches, landmarks and hazards in SQLite and reloads
them on the next run. Provides heading-gated visual loop closure with linear drift
correction, heading-aware A* routing and three exploration strategies
(expanding-circle DFS, Tremaux-style and nearest-frontier).
"""

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import sqlite3
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


CARDINAL_ANGLES_DEG = [0, 90, 180, -90]
CARDINAL_NAMES = {
    0: "NORTH(0 deg)",
    90: "WEST(+90 deg)",
    180: "SOUTH(180 deg)",
    -90: "EAST(-90 deg)",
}


def snap_to_cardinal_deg(angle_rad: float) -> int:
    deg = math.degrees(angle_rad)
    deg = (deg + 180.0) % 360.0 - 180.0
    best = min(CARDINAL_ANGLES_DEG, key=lambda c: abs(((deg - c + 180.0) % 360.0) - 180.0))
    return best


def normalize_angle_deg(deg: float) -> int:
    d = ((deg + 180.0) % 360.0) - 180.0
    return 180 if int(round(d)) == -180 else int(round(d))


def angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def relative_turn_to_continuous_deg(current_yaw_rad: float, rel_branch: str) -> int:
    cur_deg = math.degrees(current_yaw_rad)
    if rel_branch == "STRAIGHT":
        offset = 0.0
    elif rel_branch == "LEFT":
        offset = 85.0
    elif rel_branch == "RIGHT":
        offset = -85.0
    else:
        offset = 180.0
    return normalize_angle_deg(cur_deg + offset)


@dataclass
class MemoryObject:
    obj_id: int
    label: str
    x: float
    y: float
    z: float
    embedding: np.ndarray        # 384-dim L2-normalized DINOv2 vector
    parent_wp_id: int
    views: int = 1
    last_similarity: float = 1.0
    sector_hash: str = "sector_0_0"
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    best_depth_m: float = 35.0
    motion_state: str = "STATIC"


@dataclass
class WaypointNode:
    wp_id: int
    steps: int
    x: float
    y: float
    yaw_rad: float
    scene_embedding: np.ndarray  # 384-dim L2-normalized DINOv2 scene vector
    sector_hash: str
    object_ids: List[int] = field(default_factory=list)


@dataclass
class JunctionBranch:
    branch_id: int
    junction_id: int
    parent_wp_id: int
    cardinal_deg: int            # Continuous branch angle in degrees (-180..+180)
    rel_label_at_discovery: str  # "STRAIGHT", "LEFT", "RIGHT", "BORDER"
    origin_x: float
    origin_y: float
    frontier_x: float
    frontier_y: float
    # status_code:
    #   0 = OPEN_INSIDE (unvisited branch inside current circle)
    #   1 = VISITED (active or explored once)
    #   2 = PRUNED (dead-end / completed)
    #   3 = BORDER_OPENING (exit portal on current circle boundary)
    status_code: int = 0


@dataclass
class JunctionNode:
    junction_id: int
    wp_id: int
    x: float
    y: float
    branches: Dict[int, JunctionBranch] = field(default_factory=dict)


@dataclass
class HazardZone:
    hazard_id: int
    x: float
    y: float
    radius_m: float
    reason: str


class DSPTMMemory:
    def __init__(
        self,
        db_path: str,
        algo: str = "circle_dfs",
        initial_radius_m: float = 95.0,
        radius_step_m: float = 95.0,
        waypoint_spacing_m: float = 3.5,
        junction_exclusion_m: float = 20.0,
        spatial_gate_m: float = 2.5,
        similarity_gate: float = 0.85,
        momentum_alpha: float = 0.80,
        hot_cache_radius_m: float = 10.0,
        sector_size_m: float = 2000.0,
        reset_db: bool = False,
    ):
        self.db_path = db_path
        self.algo = algo
        self.current_radius_m = initial_radius_m
        self.radius_step_m = radius_step_m
        self.completed_radii: List[float] = []
        self.circle_tier: int = 1

        self.waypoint_spacing_m = waypoint_spacing_m
        self.junction_exclusion_m = junction_exclusion_m
        self.spatial_gate_m = spatial_gate_m
        self.similarity_gate = similarity_gate
        self.momentum_alpha = momentum_alpha
        self.hot_cache_radius_m = hot_cache_radius_m
        self.sector_size_m = sector_size_m

        self.hot_cache: deque = deque(maxlen=128)
        self.waypoints: Dict[int, WaypointNode] = {}
        self.adjacency: Dict[int, Dict[int, float]] = {}
        self.objects: Dict[int, MemoryObject] = {}
        self.junctions: Dict[int, JunctionNode] = {}
        self.all_branches: Dict[int, JunctionBranch] = {}
        self.hazard_zones: Dict[int, HazardZone] = {}

        self._next_wp_id = 0
        self._next_obj_id = 1
        self._next_junction_id = 1
        self._next_branch_id = 1
        self._next_hazard_id = 1
        self._temp_moving_id = 9000
        self.current_wp_id: Optional[int] = None
        self.loop_closures: int = 0
        self.fused_updates: int = 0
        self.active_astar_path: List[int] = []

        # Exploration phase: "DFS_DIVE", "HOME_TO_BRANCH", or "BACKTRACK_TO_ANCHOR"
        self.dfs_phase: str = "DFS_DIVE"
        self.homing_target_branch_id: Optional[int] = None
        self._left_open_streak: int = 0
        self._right_open_streak: int = 0
        self._straight_blocked_streak: int = 0

        # Level 3 Corridor Search Intent ("AUTO", "LEFT", "RIGHT")
        self.active_branch_bias: str = "AUTO"
        self.active_branch_id: Optional[int] = None
        self.branch_start_yaw_rad: float = 0.0
        self.branch_start_dist_m: float = 0.0
        self.post_turn_commit_until_m: float = 14.0

        # Safe-Anchor & Trajectory History Buffer
        self.safe_anchor_wp_id: int = 0
        self.safe_anchor_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.trajectory_history: deque = deque(maxlen=80)
        self.backtrack_trail: List[Tuple[float, float, float]] = []
        self.backtrack_ticks: int = 0

        self._init_sqlite(reset_db=reset_db)

    def _init_sqlite(self, reset_db: bool = False):
        """
        Persistent SQLite database across runs!
        Creates tables if they do not exist and loads any saved map state unless `reset_db=True`.
        """
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        cur = self.conn.cursor()
        if reset_db:
            cur.execute("DROP TABLE IF EXISTS waypoints")
            cur.execute("DROP TABLE IF EXISTS edges")
            cur.execute("DROP TABLE IF EXISTS objects")
            cur.execute("DROP TABLE IF EXISTS junction_branches")
            cur.execute("DROP TABLE IF EXISTS hazard_zones")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS waypoints (
                wp_id INTEGER PRIMARY KEY,
                steps INTEGER,
                x REAL,
                y REAL,
                yaw_rad REAL,
                sector_hash TEXT,
                scene_embedding BLOB
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                src_id INTEGER,
                dst_id INTEGER,
                distance_m REAL,
                PRIMARY KEY (src_id, dst_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS objects (
                obj_id INTEGER PRIMARY KEY,
                label TEXT,
                x REAL,
                y REAL,
                z REAL,
                views INTEGER,
                parent_wp_id INTEGER,
                sector_hash TEXT,
                embedding BLOB
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS junction_branches (
                branch_id INTEGER PRIMARY KEY,
                junction_id INTEGER,
                parent_wp_id INTEGER,
                cardinal_deg INTEGER,
                rel_label TEXT,
                frontier_x REAL,
                frontier_y REAL,
                status_code INTEGER
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS hazard_zones (
                hazard_id INTEGER PRIMARY KEY,
                x REAL,
                y REAL,
                radius_m REAL,
                reason TEXT
            )
        """)
        self.conn.commit()
        if not reset_db:
            self._load_existing_sqlite_map()

    def _load_existing_sqlite_map(self):
        """Restores previously saved waypoints, edges, objects, and branches from SQLite."""
        cur = self.conn.cursor()
        try:
            for r in cur.execute("SELECT wp_id, steps, x, y, yaw_rad, sector_hash, scene_embedding FROM waypoints ORDER BY wp_id ASC"):
                wp_id, steps, x, y, yaw_rad, sec, blob = r
                emb = np.frombuffer(blob, dtype=np.float32).copy() if blob else np.zeros(384, dtype=np.float32)
                self.waypoints[wp_id] = WaypointNode(
                    wp_id=wp_id, steps=steps, x=x, y=y, yaw_rad=yaw_rad, scene_embedding=emb, sector_hash=sec
                )
                self.adjacency.setdefault(wp_id, {})
                self._next_wp_id = max(self._next_wp_id, wp_id + 1)

            for src_id, dst_id, dist_m in cur.execute("SELECT src_id, dst_id, distance_m FROM edges"):
                if src_id in self.waypoints and dst_id in self.waypoints:
                    self.adjacency.setdefault(src_id, {})[dst_id] = float(dist_m)

            for r in cur.execute("SELECT obj_id, label, x, y, z, views, parent_wp_id, sector_hash, embedding FROM objects"):
                oid, label, x, y, z, views, pwp, sec, blob = r
                emb = np.frombuffer(blob, dtype=np.float32).copy() if blob else np.zeros(384, dtype=np.float32)
                self.objects[oid] = MemoryObject(
                    obj_id=oid, label=label, x=x, y=y, z=z, embedding=emb, parent_wp_id=pwp, views=views, sector_hash=sec
                )
                self._next_obj_id = max(self._next_obj_id, oid + 1)

            for r in cur.execute("SELECT branch_id, junction_id, parent_wp_id, cardinal_deg, rel_label, frontier_x, frontier_y, status_code FROM junction_branches"):
                bid, jid, pwp, cdeg, rlbl, fx, fy, scode = r
                wp_orig = self.waypoints.get(pwp)
                ox = wp_orig.x if wp_orig else fx
                oy = wp_orig.y if wp_orig else fy
                if jid not in self.junctions:
                    self.junctions[jid] = JunctionNode(junction_id=jid, wp_id=pwp, x=ox, y=oy)
                br = JunctionBranch(
                    branch_id=bid, junction_id=jid, parent_wp_id=pwp, cardinal_deg=cdeg,
                    rel_label_at_discovery=rlbl, origin_x=ox, origin_y=oy, frontier_x=fx, frontier_y=fy, status_code=scode
                )
                self.junctions[jid].branches[cdeg] = br
                self.all_branches[bid] = br
                self._next_junction_id = max(self._next_junction_id, jid + 1)
                self._next_branch_id = max(self._next_branch_id, bid + 1)

            for r in cur.execute("SELECT hazard_id, x, y, radius_m, reason FROM hazard_zones"):
                hid, hx, hy, hr, hreason = r
                self.hazard_zones[hid] = HazardZone(hazard_id=hid, x=hx, y=hy, radius_m=hr, reason=hreason)
                self._next_hazard_id = max(self._next_hazard_id, hid + 1)

            if 0 in self.waypoints:
                self.current_wp_id = 0
        except Exception:
            pass

    def _sector_hash(self, x: float, y: float) -> str:
        sx = int(math.floor(x / self.sector_size_m))
        sy = int(math.floor(y / self.sector_size_m))
        return f"sector_{sx}_{sy}"

    def _add_edge(self, u: int, v: int, dist: float):
        self.adjacency.setdefault(u, {})[v] = dist
        self.adjacency.setdefault(v, {})[u] = dist
        cur = self.conn.cursor()
        cur.execute("INSERT OR REPLACE INTO edges VALUES (?, ?, ?)", (u, v, dist))
        cur.execute("INSERT OR REPLACE INTO edges VALUES (?, ?, ?)", (v, u, dist))

    def _save_branch_sql(self, br: JunctionBranch):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO junction_branches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                br.branch_id,
                br.junction_id,
                br.parent_wp_id,
                br.cardinal_deg,
                br.rel_label_at_discovery,
                br.frontier_x,
                br.frontier_y,
                br.status_code,
            ),
        )
        self.conn.commit()

    def is_in_hazard_zone(self, x: float, y: float, extra_margin_m: float = 0.0) -> bool:
        for hz in self.hazard_zones.values():
            if math.hypot(x - hz.x, y - hz.y) <= (hz.radius_m + extra_margin_m):
                return True
        return False

    def compute_hazard_repulsion_steer(self, agent_x: float, agent_y: float, agent_yaw_rad: float) -> float:
        return 0.0

    def record_safe_trajectory_step(
        self,
        x: float,
        y: float,
        yaw_rad: float,
        is_safe_corridor: bool,
    ):
        if self.dfs_phase == "BACKTRACK_TO_ANCHOR":
            return

        wp_id = self.current_wp_id if self.current_wp_id is not None else 0
        if not self.trajectory_history or math.hypot(x - self.trajectory_history[-1][0], y - self.trajectory_history[-1][1]) >= 0.45:
            self.trajectory_history.append((x, y, yaw_rad, wp_id))

        if is_safe_corridor and self.active_branch_bias == "AUTO" and len(self.trajectory_history) >= 16:
            anchor_entry = self.trajectory_history[-16]
            if not self.is_in_hazard_zone(anchor_entry[0], anchor_entry[1], extra_margin_m=2.0):
                self.safe_anchor_pose = (anchor_entry[0], anchor_entry[1], anchor_entry[2])
                self.safe_anchor_wp_id = anchor_entry[3]

    def trigger_backtrack_and_purge(
        self,
        agent_x: float,
        agent_y: float,
        agent_yaw_rad: float,
        obs_dist_m: float = 4.0,
        reason: str = "OBSTRUCTION",
    ) -> str:
        d_hz = max(2.5, min(obs_dist_m, 7.0))
        hz_x = agent_x + d_hz * math.cos(agent_yaw_rad)
        hz_y = agent_y + d_hz * math.sin(agent_yaw_rad)

        if not self.is_in_hazard_zone(hz_x, hz_y, extra_margin_m=-2.5):
            hid = self._next_hazard_id
            self._next_hazard_id += 1
            hz = HazardZone(hazard_id=hid, x=hz_x, y=hz_y, radius_m=6.5, reason=reason)
            self.hazard_zones[hid] = hz
            cur = self.conn.cursor()
            cur.execute("INSERT OR REPLACE INTO hazard_zones VALUES (?, ?, ?, ?, ?)", (hid, hz_x, hz_y, 6.5, reason))
            self.conn.commit()

        if self.active_branch_id is not None and self.active_branch_id in self.all_branches:
            br = self.all_branches[self.active_branch_id]
            br.status_code = 2
            self._save_branch_sql(br)

        for br in self.all_branches.values():
            if br.status_code == 0 and self.is_in_hazard_zone(br.frontier_x, br.frontier_y, extra_margin_m=1.5):
                br.status_code = 2
                self._save_branch_sql(br)

        anchor_id = max(0, self.safe_anchor_wp_id)
        bad_wp_ids = [wid for wid in self.waypoints if wid > anchor_id]
        if bad_wp_ids:
            for wid in bad_wp_ids:
                self.waypoints.pop(wid, None)
                self.adjacency.pop(wid, None)
            for nbr_map in self.adjacency.values():
                for wid in bad_wp_ids:
                    nbr_map.pop(wid, None)
            cur = self.conn.cursor()
            cur.execute("DELETE FROM waypoints WHERE wp_id > ?", (anchor_id,))
            cur.execute("DELETE FROM edges WHERE src_id > ? OR dst_id > ?", (anchor_id, anchor_id))
            self.conn.commit()
            if self.anchor_id_exists(anchor_id):
                self.current_wp_id = anchor_id

        trail: List[Tuple[float, float, float]] = []
        for hx, hy, hyaw, hwp in reversed(self.trajectory_history):
            if math.hypot(hx - agent_x, hy - agent_y) >= 0.8:
                trail.append((hx, hy, hyaw))
            if len(trail) >= 20:
                break
        anchor_yaw = self.safe_anchor_pose[2]
        bx = agent_x - 8.0 * math.cos(anchor_yaw)
        by = agent_y - 8.0 * math.sin(anchor_yaw)
        trail.append((bx, by, anchor_yaw))

        for _ in range(min(6, len(self.trajectory_history) - 1)):
            self.trajectory_history.pop()

        self.backtrack_trail = trail
        self.backtrack_ticks = 0
        self.dfs_phase = "BACKTRACK_TO_ANCHOR"
        self.active_branch_bias = "AUTO"
        self.active_branch_id = None
        return f"BACKTRACKING TO SAFE ANCHOR WP#{anchor_id} (Purged {len(bad_wp_ids)} bad WPs)"

    def anchor_id_exists(self, wp_id: int) -> bool:
        return wp_id in self.waypoints

    def step_backtrack_control(
        self,
        agent_x: float,
        agent_y: float,
        agent_yaw_rad: float,
        center_clear_m: float,
        left_clear_m: float,
        right_clear_m: float,
        rear_obs_dist_m: Optional[float] = None,
    ) -> Tuple[bool, float, float, float, str]:
        """
        Rear-Protected Backtracking:
          - Monitors `rear_obs_dist_m` from the Rear Obstruction Sensor & Rear Camera.
          - If an obstacle/pedestrian is within 2.6m behind the car, pauses reversing (`brake=0.85`)
            until the rear path is clear!
        Returns: (still_backtracking, reverse_throttle, reverse_steer, reverse_brake, status_str)
        """
        if rear_obs_dist_m is not None and rear_obs_dist_m < 2.6:
            # Rear obstacle detected! Pause reversing safely (or exit backtrack if front is already clear)
            if center_clear_m >= 9.5:
                self.dfs_phase = "DFS_DIVE"
                self.backtrack_trail = []
                self.backtrack_ticks = 0
                return False, 0.0, 0.0, 0.0, f"REAR BLOCKED ({rear_obs_dist_m:.1f}m) -> RESUME FORWARD"
            return True, 0.0, 0.0, 0.85, f"HOLDING REVERSE: REAR OBSTACLE AT {rear_obs_dist_m:.1f}m!"

        self.backtrack_ticks = getattr(self, "backtrack_ticks", 0) + 1
        while len(self.backtrack_trail) > 1:
            tx, ty, tyaw = self.backtrack_trail[0]
            if math.hypot(agent_x - tx, agent_y - ty) < 1.4:
                self.backtrack_trail.pop(0)
            else:
                break

        if (self.backtrack_ticks >= 16 and (center_clear_m > 12.5 or max(left_clear_m, right_clear_m) > 15.0)) or self.backtrack_ticks >= 36:
            self.dfs_phase = "DFS_DIVE"
            self.backtrack_trail = []
            self.backtrack_ticks = 0
            if center_clear_m >= 10.0:
                self.active_branch_bias = "AUTO"
            elif left_clear_m > right_clear_m + 1.5 and left_clear_m >= 11.5:
                self.active_branch_bias = "LEFT"
                self.branch_start_yaw_rad = agent_yaw_rad
            elif right_clear_m >= 11.5:
                self.active_branch_bias = "RIGHT"
                self.branch_start_yaw_rad = agent_yaw_rad
            else:
                self.active_branch_bias = "AUTO"
            return False, 0.0, 0.0, 0.0, f"REACHED SAFE ANCHOR -> RESUME {self.active_branch_bias}"

        tx, ty, tyaw = self.backtrack_trail[0]
        dist_rem = math.hypot(agent_x - self.backtrack_trail[-1][0], agent_y - self.backtrack_trail[-1][1])

        dx = tx - agent_x
        dy = ty - agent_y
        rear_heading = (agent_yaw_rad + math.pi + math.pi) % (2.0 * math.pi) - math.pi
        desired_rear_yaw = math.atan2(dy, dx)
        rear_err = (desired_rear_yaw - rear_heading + math.pi) % (2.0 * math.pi) - math.pi

        swing_front_right = right_clear_m >= left_clear_m
        bias_s = -0.35 if swing_front_right else +0.35
        rev_steer = float(np.clip(0.55 * (-rear_err * 0.85) + 0.45 * bias_s, -0.55, +0.55))
        return True, 0.42, rev_steer, 0.0, f"REWINDING TO SAFE ANCHOR ({dist_rem:.1f}m left)"

    def update_waypoint(
        self,
        steps: int,
        x: float,
        y: float,
        yaw_rad: float,
        scene_embedding: np.ndarray,
        is_safe_to_record: bool = True,
    ) -> Tuple[int, Optional[Tuple[float, float, float]]]:
        """
        Heading-gated loop closure with linear drift correction:
          - Verifies heading consistency (`abs(dyaw) < 35 deg`) on DINOv2 loop closures.
          - Relaxes the chain of recent waypoints along the loop smoothly and returns
            `(corrected_x, corrected_y, corrected_yaw_rad)`.
        """
        for br in self.all_branches.values():
            if br.status_code == 0 and math.hypot(x - br.frontier_x, y - br.frontier_y) < 7.5:
                br.status_code = 1
                self._save_branch_sql(br)

        if not is_safe_to_record or self.dfs_phase == "BACKTRACK_TO_ANCHOR" or self.is_in_hazard_zone(x, y):
            return (self.current_wp_id or 0), None

        if self.current_wp_id is not None and self.current_wp_id in self.waypoints:
            last_wp = self.waypoints[self.current_wp_id]
            dist_from_last = math.hypot(x - last_wp.x, y - last_wp.y)
            if dist_from_last < self.waypoint_spacing_m:
                return self.current_wp_id, None

        wp_id = self._next_wp_id
        self._next_wp_id += 1
        sec = self._sector_hash(x, y)

        corrected_pose = None
        for old_id, old_wp in self.waypoints.items():
            if wp_id - old_id < 6:
                continue
            spatial_dist = math.hypot(x - old_wp.x, y - old_wp.y)
            dyaw = (old_wp.yaw_rad - yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            if spatial_dist < 8.0 and abs(dyaw) < math.radians(38.0):
                sim = float(np.dot(scene_embedding, old_wp.scene_embedding))
                if sim > 0.88:
                    dx_err = old_wp.x - x
                    dy_err = old_wp.y - y
                    # Smoothly relax the preceding K waypoints along the loop
                    chain_ids = sorted([wid for wid in self.waypoints if old_id < wid < wp_id])[-10:]
                    n_chain = max(1, len(chain_ids))
                    cur = self.conn.cursor()
                    for idx_c, c_wid in enumerate(chain_ids):
                        w_node = self.waypoints[c_wid]
                        ratio = float(idx_c + 1) / float(n_chain + 1) * 0.65
                        w_node.x += ratio * dx_err
                        w_node.y += ratio * dy_err
                        w_node.yaw_rad = (w_node.yaw_rad + ratio * dyaw + math.pi) % (2.0 * math.pi) - math.pi
                        cur.execute(
                            "UPDATE waypoints SET x=?, y=?, yaw_rad=? WHERE wp_id=?",
                            (w_node.x, w_node.y, w_node.yaw_rad, c_wid),
                        )

                    x = x + 0.65 * dx_err
                    y = y + 0.65 * dy_err
                    yaw_rad = (yaw_rad + 0.65 * dyaw + math.pi) % (2.0 * math.pi) - math.pi
                    corrected_pose = (x, y, yaw_rad)
                    self._add_edge(wp_id, old_id, math.hypot(x - old_wp.x, y - old_wp.y))
                    self.loop_closures += 1
                    break

        node = WaypointNode(
            wp_id=wp_id,
            steps=steps,
            x=x,
            y=y,
            yaw_rad=yaw_rad,
            scene_embedding=scene_embedding.copy(),
            sector_hash=sec,
        )
        self.waypoints[wp_id] = node
        self.adjacency.setdefault(wp_id, {})

        if self.current_wp_id is not None and self.current_wp_id in self.waypoints:
            prev_wp = self.waypoints[self.current_wp_id]
            d = math.hypot(x - prev_wp.x, y - prev_wp.y)
            self._add_edge(self.current_wp_id, wp_id, d)

        self.current_wp_id = wp_id

        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO waypoints VALUES (?, ?, ?, ?, ?, ?, ?)",
            (wp_id, steps, x, y, yaw_rad, sec, node.scene_embedding.tobytes()),
        )
        self.conn.commit()
        return wp_id, corrected_pose

    def observe_object(
        self,
        label: str,
        world_x: float,
        world_y: float,
        world_z: float,
        embedding: np.ndarray,
        agent_x: float,
        agent_y: float,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        obs_depth_m: float = 10.0,
        motion_state: str = "STATIC",
    ) -> Tuple[MemoryObject, bool]:
        """
        Moving objects (`MOVING_AHEAD`, `ONCOMING`, `CROSSING`) update
        the 10m Hot Cache for immediate safety without smearing static landmark positions in SQLite!
        """
        if math.hypot(world_x - agent_x, world_y - agent_y) <= self.hot_cache_radius_m:
            self.hot_cache.append((world_x, world_y, label))

        if motion_state in ("MOVING_AHEAD", "ONCOMING", "CROSSING") or label == "road_hazard":
            self._temp_moving_id += 1
            temp_obj = MemoryObject(
                obj_id=self._temp_moving_id,
                label=label,
                x=world_x,
                y=world_y,
                z=world_z,
                embedding=embedding,
                parent_wp_id=self.current_wp_id or 0,
                views=1,
                last_bbox=bbox,
                best_depth_m=obs_depth_m,
                motion_state=motion_state,
            )
            return temp_obj, False

        best_match: Optional[MemoryObject] = None
        best_score = -1.0
        effective_spatial_gate = max(self.spatial_gate_m, obs_depth_m * 0.40)

        for obj in self.objects.values():
            same_class = (obj.label == label)
            dist_2d_world = math.hypot(world_x - obj.x, world_y - obj.y)
            sim = float(np.dot(obj.embedding, embedding))

            screen_close = False
            if bbox is not None and obj.last_bbox is not None and same_class:
                cx_new = 0.5 * (bbox[0] + bbox[2])
                cy_new = 0.5 * (bbox[1] + bbox[3])
                cx_old = 0.5 * (obj.last_bbox[0] + obj.last_bbox[2])
                cy_old = 0.5 * (obj.last_bbox[1] + obj.last_bbox[3])
                box_diag = max(40.0, math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                if math.hypot(cx_new - cx_old, cy_new - cy_old) < box_diag * 1.35:
                    screen_close = True

            spatial_ok = (
                (dist_2d_world <= effective_spatial_gate)
                or (same_class and dist_2d_world <= effective_spatial_gate * 1.5)
                or screen_close
            )
            sim_thresh = 0.70 if (same_class and (screen_close or dist_2d_world <= 5.0)) else self.similarity_gate

            if spatial_ok and sim >= sim_thresh:
                score = sim + (0.15 if same_class else 0.0) + (0.10 if screen_close else 0.0)
                if score > best_score:
                    best_score = score
                    best_match = obj

        parent_wp = self.current_wp_id if self.current_wp_id is not None else 0

        if best_match is not None:
            a = self.momentum_alpha
            sim = float(np.dot(best_match.embedding, embedding))
            blended = a * best_match.embedding + (1.0 - a) * embedding
            norm = float(np.linalg.norm(blended))
            if norm > 1e-6:
                best_match.embedding = (blended / norm).astype(np.float32)

            pos_alpha = 0.60 if obs_depth_m < best_match.best_depth_m else 0.85
            best_match.x = pos_alpha * best_match.x + (1.0 - pos_alpha) * world_x
            best_match.y = pos_alpha * best_match.y + (1.0 - pos_alpha) * world_y
            best_match.z = pos_alpha * best_match.z + (1.0 - pos_alpha) * world_z
            best_match.best_depth_m = min(best_match.best_depth_m, obs_depth_m)
            best_match.views += 1
            best_match.last_similarity = sim
            best_match.last_bbox = bbox
            best_match.motion_state = motion_state
            self.fused_updates += 1

            cur = self.conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO objects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    best_match.obj_id,
                    best_match.label,
                    best_match.x,
                    best_match.y,
                    best_match.z,
                    best_match.views,
                    best_match.parent_wp_id,
                    best_match.sector_hash,
                    best_match.embedding.tobytes(),
                ),
            )
            self.conn.commit()
            return best_match, False

        obj_id = self._next_obj_id
        self._next_obj_id += 1
        sec = self._sector_hash(world_x, world_y)
        new_obj = MemoryObject(
            obj_id=obj_id,
            label=label,
            x=world_x,
            y=world_y,
            z=world_z,
            embedding=embedding.copy(),
            parent_wp_id=parent_wp,
            views=1,
            last_similarity=1.0,
            sector_hash=sec,
            last_bbox=bbox,
            best_depth_m=obs_depth_m,
            motion_state=motion_state,
        )
        self.objects[obj_id] = new_obj
        if parent_wp in self.waypoints:
            self.waypoints[parent_wp].object_ids.append(obj_id)

        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO objects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_obj.obj_id,
                new_obj.label,
                new_obj.x,
                new_obj.y,
                new_obj.z,
                new_obj.views,
                new_obj.parent_wp_id,
                new_obj.sector_hash,
                new_obj.embedding.tobytes(),
            ),
        )
        self.conn.commit()
        return new_obj, True

    def compute_frontier_novelty_weights(
        self, agent_x: float, agent_y: float, agent_yaw_rad: float, sector_angles_deg: List[float]
    ) -> List[float]:
        weights: List[float] = []
        n_sec = len(sector_angles_deg)
        mid_idx = n_sec // 2
        for idx in range(n_sec):
            dist_from_center = abs(idx - mid_idx)
            w = 1.25 if dist_from_center == 0 else (1.00 if dist_from_center == 1 else 0.80)
            weights.append(w)
        return weights

    def _passively_log_side_branches(
        self,
        agent_x: float,
        agent_y: float,
        agent_yaw_rad: float,
        open_branches: Dict[str, bool],
        left_fender_m: float,
        right_fender_m: float,
        crosswalk_ahead: bool = False,
    ) -> Optional[JunctionNode]:
        if self.current_wp_id is None:
            return None

        if open_branches.get("LEFT", False) and left_fender_m > 11.0:
            self._left_open_streak += 1
        else:
            self._left_open_streak = 0

        if open_branches.get("RIGHT", False) and right_fender_m > 11.0:
            self._right_open_streak += 1
        else:
            self._right_open_streak = 0

        req_streak = 1 if crosswalk_ahead else 2
        valid_sides = []
        if self._left_open_streak >= req_streak:
            valid_sides.append("LEFT")
        if self._right_open_streak >= req_streak:
            valid_sides.append("RIGHT")

        if not valid_sides:
            return None

        jnode: Optional[JunctionNode] = None
        for j in self.junctions.values():
            if math.hypot(agent_x - j.x, agent_y - j.y) <= self.junction_exclusion_m:
                jnode = j
                break

        if jnode is None:
            jid = self._next_junction_id
            self._next_junction_id += 1
            jnode = JunctionNode(junction_id=jid, wp_id=self.current_wp_id, x=agent_x, y=agent_y)
            self.junctions[jid] = jnode

            cur_deg = normalize_angle_deg(math.degrees(agent_yaw_rad))
            cur_rad = math.radians(cur_deg)
            bid = self._next_branch_id
            self._next_branch_id += 1
            cur_br = JunctionBranch(
                branch_id=bid,
                junction_id=jid,
                parent_wp_id=self.current_wp_id,
                cardinal_deg=cur_deg,
                rel_label_at_discovery="STRAIGHT",
                origin_x=agent_x,
                origin_y=agent_y,
                frontier_x=agent_x + 14.0 * math.cos(cur_rad),
                frontier_y=agent_y + 14.0 * math.sin(cur_rad),
                status_code=1,
            )
            jnode.branches[cur_deg] = cur_br
            self.all_branches[bid] = cur_br
            self._save_branch_sql(cur_br)

        for side_rel in valid_sides:
            branch_deg = relative_turn_to_continuous_deg(agent_yaw_rad, side_rel)
            if any(abs(angle_diff_deg(branch_deg, existing_deg)) < 38.0 for existing_deg in jnode.branches):
                continue
            rad = math.radians(branch_deg)
            fx = jnode.x + 14.0 * math.cos(rad)
            fy = jnode.y + 14.0 * math.sin(rad)

            if self.is_in_hazard_zone(fx, fy, extra_margin_m=1.5):
                continue

            already_visited = any(
                (self.current_wp_id - wp.wp_id) > 3 and math.hypot(fx - wp.x, fy - wp.y) < 16.0
                for wp in self.waypoints.values()
            )
            f_dist_origin = math.hypot(fx, fy)
            status = 1 if already_visited else (0 if f_dist_origin <= self.current_radius_m else 3)

            bid = self._next_branch_id
            self._next_branch_id += 1
            br = JunctionBranch(
                branch_id=bid,
                junction_id=jnode.junction_id,
                parent_wp_id=jnode.wp_id,
                cardinal_deg=branch_deg,
                rel_label_at_discovery=side_rel,
                origin_x=jnode.x,
                origin_y=jnode.y,
                frontier_x=fx,
                frontier_y=fy,
                status_code=status,
            )
            jnode.branches[branch_deg] = br
            self.all_branches[bid] = br
            self._save_branch_sql(br)

        return jnode

    def _record_border_opening(self, agent_x: float, agent_y: float, heading_deg: int) -> JunctionBranch:
        for br in self.all_branches.values():
            if br.status_code == 3 and math.hypot(agent_x - br.origin_x, agent_y - br.origin_y) < 12.0:
                return br

        jid = self._next_junction_id
        self._next_junction_id += 1
        wp_id = self.current_wp_id or 0
        jnode = JunctionNode(junction_id=jid, wp_id=wp_id, x=agent_x, y=agent_y)
        self.junctions[jid] = jnode

        rad = math.radians(heading_deg)
        bid = self._next_branch_id
        self._next_branch_id += 1
        br = JunctionBranch(
            branch_id=bid,
            junction_id=jid,
            parent_wp_id=wp_id,
            cardinal_deg=heading_deg,
            rel_label_at_discovery="BORDER",
            origin_x=agent_x,
            origin_y=agent_y,
            frontier_x=agent_x + 12.0 * math.cos(rad),
            frontier_y=agent_y + 12.0 * math.sin(rad),
            status_code=3,
        )
        jnode.branches[heading_deg] = br
        self.all_branches[bid] = br
        self._save_branch_sql(br)
        return br

    def _expand_circle_if_ready(self, agent_x: float, agent_y: float) -> Optional[JunctionBranch]:
        open_inside = [
            b for b in self.all_branches.values()
            if b.status_code == 0 and not self.is_in_hazard_zone(b.frontier_x, b.frontier_y)
        ]
        if open_inside:
            return min(open_inside, key=lambda b: math.hypot(agent_x - b.origin_x, agent_y - b.origin_y))

        self.completed_radii.append(self.current_radius_m)
        self.current_radius_m += self.radius_step_m
        self.circle_tier += 1

        border_openings = [b for b in self.all_branches.values() if b.status_code == 3]
        for b in border_openings:
            b.status_code = 0
            self._save_branch_sql(b)

        if border_openings:
            return min(border_openings, key=lambda b: math.hypot(agent_x - b.origin_x, agent_y - b.origin_y))
        return None

    def update_dynamic_branch_bias(
        self,
        agent_x: float,
        agent_y: float,
        agent_yaw_rad: float,
        total_dist_m: float,
        open_branches: Dict[str, bool],
        branch_depths_m: Dict[str, float],
        left_fender_m: float,
        right_fender_m: float,
        crosswalk_ahead: bool = False,
        road_arrow_dir: str = "",
        guides_locked: bool = False,
    ) -> Tuple[str, str]:
        """
          - Actively dispatches between `circle_dfs` (with live boundary turnaround & `HOME_TO_BRANCH`),
            `tremaux` (least-visited junction branch selection), and `yamauchi` (nearest global frontier).
        """
        dist_from_origin = math.hypot(agent_x, agent_y)

        # 1. If Level 2 is acquiring a LEFT or RIGHT road opening, release as soon as Level 2 locks onto the new road's guides!
        if self.active_branch_bias in ("LEFT", "RIGHT"):
            turned_deg = abs(angle_diff_deg(math.degrees(agent_yaw_rad), math.degrees(self.branch_start_yaw_rad)))
            traveled_in_turn = total_dist_m - self.branch_start_dist_m

            # Only abort a side turn if it is blocked BEFORE the vehicle has started rotating (< 6 deg and < 2.5m)
            if turned_deg < 6.0 and traveled_in_turn < 2.5 and branch_depths_m.get(self.active_branch_bias, 0.0) < 8.5:
                opp_dir = "RIGHT" if self.active_branch_bias == "LEFT" else "LEFT"
                if open_branches.get("STRAIGHT", False):
                    self.active_branch_bias = "AUTO"
                    self.post_turn_commit_until_m = total_dist_m + 14.0
                    return "AUTO", f"[{self.algo.upper()}] ABORT SHALLOW TURN -> FOLLOW STRAIGHT ROAD"
                elif open_branches.get(opp_dir, False) and branch_depths_m.get(opp_dir, 0.0) >= 14.0:
                    self.active_branch_bias = opp_dir
                    self.branch_start_yaw_rad = agent_yaw_rad
                    self.branch_start_dist_m = total_dist_m
                    return opp_dir, f"[{self.algo.upper()}] SWITCH BLOCKED TURN -> {opp_dir}"

            if (
                (turned_deg >= 35.0 and guides_locked)
                or (turned_deg >= 62.0 and open_branches.get("STRAIGHT", False))
                or (guides_locked and branch_depths_m.get("STRAIGHT", 0.0) >= 25.0 and traveled_in_turn >= 6.0)
                or traveled_in_turn > 20.0
            ):
                completed_dir = self.active_branch_bias
                self.active_branch_bias = "AUTO"
                self.post_turn_commit_until_m = total_dist_m + 16.0
                return "AUTO", f"[{self.algo.upper()}] NEW ROAD GUIDES LOCKED ({completed_dir}) -> FOLLOW ROAD"
            return self.active_branch_bias, f"[{self.algo.upper()}] SEARCHING {self.active_branch_bias} ROAD GUIDES ({turned_deg:.0f} deg)"

        # 2. Log side branches at intersections
        active_jnode = None
        if dist_from_origin < self.current_radius_m - 3.0 or self.algo in ("tremaux", "yamauchi"):
            active_jnode = self._passively_log_side_branches(
                agent_x, agent_y, agent_yaw_rad, open_branches, left_fender_m, right_fender_m, crosswalk_ahead=crosswalk_ahead
            )

        # 3. Respect post-turn stabilization window
        if total_dist_m < self.post_turn_commit_until_m and open_branches.get("STRAIGHT", False):
            return "AUTO", f"[{self.algo.upper()}] LANE FOLLOW (r={dist_from_origin:.0f}m / R={self.current_radius_m:.0f}m)"

        # 4. Active Circle Boundary Check for `circle_dfs`:
        # When crossing `current_radius_m`, record a BORDER_OPENING and either take an inward
        # intersection turn or expand the circle if all inner branches are visited (never do a blind mid-block U-turn!).
        if self.algo == "circle_dfs" and dist_from_origin >= self.current_radius_m and self.dfs_phase == "DFS_DIVE":
            cur_deg = normalize_angle_deg(math.degrees(agent_yaw_rad))
            if open_branches.get("STRAIGHT", False):
                self._record_border_opening(agent_x, agent_y, cur_deg)

            next_br = self._expand_circle_if_ready(agent_x, agent_y)
            if next_br is not None:
                if math.hypot(agent_x - next_br.origin_x, agent_y - next_br.origin_y) < 12.5:
                    next_br.status_code = 1
                    self._save_branch_sql(next_br)
                    return "AUTO", f"[CIRCLE_DFS] R={self.current_radius_m:.0f}m EXPANDED -> EXIT PORTAL B#{next_br.branch_id}"
                else:
                    self.dfs_phase = "HOME_TO_BRANCH"
                    self.homing_target_branch_id = next_br.branch_id
                    if self.current_wp_id is not None:
                        self.plan_astar_path(self.current_wp_id, next_br.parent_wp_id)
                    return "AUTO", f"[CIRCLE_DFS] HIT R={self.current_radius_m:.0f}m -> HOMING TO B#{next_br.branch_id}"

        # 5. If homing to an open branch (`HOME_TO_BRANCH`), strictly respect Level 2 road guides on straight segments
        # and acquire an open LEFT/RIGHT turn at intersections that leads back toward `target_br`!
        if self.dfs_phase == "HOME_TO_BRANCH" and self.homing_target_branch_id in self.all_branches:
            target_br = self.all_branches[self.homing_target_branch_id]
            dist_to_branch = math.hypot(agent_x - target_br.origin_x, agent_y - target_br.origin_y)
            if dist_to_branch <= 9.5:
                diff_deg = angle_diff_deg(target_br.cardinal_deg, math.degrees(agent_yaw_rad))
                side_blocked = (
                    (diff_deg > 25 and (left_fender_m < 6.8 or branch_depths_m.get("LEFT", 0.0) < 9.5))
                    or (diff_deg < -25 and (right_fender_m < 6.8 or branch_depths_m.get("RIGHT", 0.0) < 9.5))
                    or self.is_in_hazard_zone(target_br.frontier_x, target_br.frontier_y)
                )
                if side_blocked:
                    target_br.status_code = 2
                    self._save_branch_sql(target_br)
                    next_br = self._expand_circle_if_ready(agent_x, agent_y)
                    if next_br is not None and next_br.branch_id != target_br.branch_id:
                        self.homing_target_branch_id = next_br.branch_id
                        if self.current_wp_id is not None:
                            self.plan_astar_path(self.current_wp_id, next_br.parent_wp_id)
                        return "AUTO", f"[{self.algo.upper()}] PRUNED B#{target_br.branch_id} -> HOME B#{next_br.branch_id}"
                    self.dfs_phase = "DFS_DIVE"
                    self.homing_target_branch_id = None
                    self.active_astar_path = []
                    return "AUTO", f"[{self.algo.upper()}] PRUNED B#{target_br.branch_id} -> RESUME DIVE"

                target_br.status_code = 1
                self._save_branch_sql(target_br)
                self.dfs_phase = "DFS_DIVE"
                self.homing_target_branch_id = None
                self.active_astar_path = []
                self.active_branch_id = target_br.branch_id
                self.branch_start_yaw_rad = agent_yaw_rad
                self.branch_start_dist_m = total_dist_m
                self.active_branch_bias = "LEFT" if diff_deg > 20 else ("RIGHT" if diff_deg < -20 else "AUTO")
                return self.active_branch_bias, f"[{self.algo.upper()}] ENTER B#{target_br.branch_id} ({self.active_branch_bias})"
            else:
                # At a major intersection while homing, only take a side branch if it is deeply open (>=28m, fender >14m)
                # and not still approaching a crosswalk from afar
                left_turn_ok = (
                    open_branches.get("LEFT", False)
                    and branch_depths_m.get("LEFT", 0.0) >= 28.0
                    and left_fender_m > 14.0
                    and not crosswalk_ahead
                    and road_arrow_dir != "RIGHT"
                )
                right_turn_ok = (
                    open_branches.get("RIGHT", False)
                    and branch_depths_m.get("RIGHT", 0.0) >= 28.0
                    and right_fender_m > 14.0
                    and not crosswalk_ahead
                    and road_arrow_dir != "LEFT"
                )
                if left_turn_ok or right_turn_ok:
                    to_br_deg = math.degrees(math.atan2(target_br.origin_y - agent_y, target_br.origin_x - agent_x))
                    rel_to_br = angle_diff_deg(to_br_deg, math.degrees(agent_yaw_rad))
                    if rel_to_br > 20.0 and left_turn_ok:
                        self.active_branch_bias = "LEFT"
                        self.branch_start_yaw_rad = agent_yaw_rad
                        self.branch_start_dist_m = total_dist_m
                        return "LEFT", f"[{self.algo.upper()}] HOMING TURN LEFT TOWARD B#{target_br.branch_id}"
                    elif rel_to_br < -20.0 and right_turn_ok:
                        self.active_branch_bias = "RIGHT"
                        self.branch_start_yaw_rad = agent_yaw_rad
                        self.branch_start_dist_m = total_dist_m
                        return "RIGHT", f"[{self.algo.upper()}] HOMING TURN RIGHT TOWARD B#{target_br.branch_id}"
                if open_branches.get("STRAIGHT", False):
                    return "AUTO", f"[{self.algo.upper()}] HOMING TO B#{target_br.branch_id} ({dist_to_branch:.1f}m)"

        # 6. Algorithm-Specific Branch Selection:
        #    - `tremaux`: Immediately takes unvisited (status=0) side branches at the current junction!
        #    - `yamauchi`: Routes to the nearest unvisited frontier if closer than continuing straight!
        if self.algo == "tremaux" and active_jnode is not None:
            unvisited_here = [b for b in active_jnode.branches.values() if b.status_code == 0]
            if unvisited_here:
                chosen_br = unvisited_here[0]
                chosen_br.status_code = 1
                self._save_branch_sql(chosen_br)
                self.active_branch_id = chosen_br.branch_id
                self.branch_start_yaw_rad = agent_yaw_rad
                self.branch_start_dist_m = total_dist_m
                self.active_branch_bias = chosen_br.rel_label_at_discovery if chosen_br.rel_label_at_discovery in ("LEFT", "RIGHT") else "AUTO"
                return self.active_branch_bias, f"[TREMAUX] EXPLORING UNVISITED {self.active_branch_bias} B#{chosen_br.branch_id}"

        if self.algo == "yamauchi":
            open_frontiers = [b for b in self.all_branches.values() if b.status_code == 0]
            if open_frontiers:
                nearest_f = min(open_frontiers, key=lambda b: math.hypot(agent_x - b.origin_x, agent_y - b.origin_y))
                d_f = math.hypot(agent_x - nearest_f.origin_x, agent_y - nearest_f.origin_y)
                if d_f <= 10.0 and nearest_f.rel_label_at_discovery in ("LEFT", "RIGHT"):
                    nearest_f.status_code = 1
                    self._save_branch_sql(nearest_f)
                    self.active_branch_id = nearest_f.branch_id
                    self.branch_start_yaw_rad = agent_yaw_rad
                    self.branch_start_dist_m = total_dist_m
                    self.active_branch_bias = nearest_f.rel_label_at_discovery
                    return self.active_branch_bias, f"[YAMAUCHI] NEAREST FRONTIER B#{nearest_f.branch_id} ({self.active_branch_bias})"

        # 7. Normal Dive: Keep following the live road corridor while open ahead
        if open_branches.get("STRAIGHT", False):
            self._straight_blocked_streak = 0
            return "AUTO", f"[{self.algo.upper()}] LANE FOLLOW (r={dist_from_origin:.0f}m / R={self.current_radius_m:.0f}m)"

        self._straight_blocked_streak += 1
        if self._straight_blocked_streak < 2:
            return "AUTO", f"[{self.algo.upper()}] LANE FOLLOW (r={dist_from_origin:.0f}m / R={self.current_radius_m:.0f}m)"

        # 8. Horizon ahead is blocked (T-junction / corner) -> dynamically acquire open Left or Right road!
        left_ok = open_branches.get("LEFT", False) and (left_fender_m > 7.0)
        right_ok = open_branches.get("RIGHT", False) and (right_fender_m > 7.0)

        left_rad = agent_yaw_rad + math.radians(75.0)
        right_rad = agent_yaw_rad - math.radians(75.0)
        if self.is_in_hazard_zone(agent_x + 10.0 * math.cos(left_rad), agent_y + 10.0 * math.sin(left_rad)):
            left_ok = False
        if self.is_in_hazard_zone(agent_x + 10.0 * math.cos(right_rad), agent_y + 10.0 * math.sin(right_rad)):
            right_ok = False

        chosen_bias = "AUTO"
        if road_arrow_dir == "LEFT" and left_ok:
            chosen_bias = "LEFT"
        elif road_arrow_dir == "RIGHT" and right_ok:
            chosen_bias = "RIGHT"
        elif left_ok and (not right_ok or branch_depths_m.get("LEFT", 0.0) >= branch_depths_m.get("RIGHT", 0.0)):
            chosen_bias = "LEFT"
        elif right_ok:
            chosen_bias = "RIGHT"

        if chosen_bias in ("LEFT", "RIGHT"):
            self.active_branch_bias = chosen_bias
            self.branch_start_yaw_rad = agent_yaw_rad
            self.branch_start_dist_m = total_dist_m
            return chosen_bias, f"[{self.algo.upper()}] T-JUNCTION -> ACQUIRE {chosen_bias} ROAD"

        # 9. All forward branches obstructed -> Rewind to SafeAnchor and home to nearest open branch!
        next_br = self._expand_circle_if_ready(agent_x, agent_y)
        if next_br is not None and self.current_wp_id is not None:
            self.homing_target_branch_id = next_br.branch_id
            self.plan_astar_path(self.current_wp_id, next_br.parent_wp_id)
        msg = self.trigger_backtrack_and_purge(agent_x, agent_y, agent_yaw_rad, obs_dist_m=6.0, reason="DEAD_END")
        return "AUTO", msg

    def count_unvisited_branches(self) -> int:
        return sum(1 for b in self.all_branches.values() if b.status_code == 0)

    def count_border_openings(self) -> int:
        return sum(1 for b in self.all_branches.values() if b.status_code == 3)

    def plan_astar_path(self, start_wp_id: int, goal_wp_id: int, start_yaw_rad: Optional[float] = None) -> List[int]:
        """
        Nav2 SmacPlanner-inspired Heading-Aware A* Search:
          - Penalizes edges that require a 180-deg wrong-way reversal against the recorded
            waypoint heading (`yaw_rad`) or current vehicle heading (`start_yaw_rad`),
            preferring forward-traversable loops when available.
        """
        if start_wp_id not in self.waypoints or goal_wp_id not in self.waypoints:
            return []
        if start_wp_id == goal_wp_id:
            return [start_wp_id]

        goal_wp = self.waypoints[goal_wp_id]

        def heuristic(nid: int) -> float:
            w = self.waypoints[nid]
            return math.hypot(w.x - goal_wp.x, w.y - goal_wp.y)

        init_yaw = start_yaw_rad if start_yaw_rad is not None else self.waypoints[start_wp_id].yaw_rad
        open_heap = [(heuristic(start_wp_id), 0.0, start_wp_id, init_yaw, [start_wp_id])]
        best_g: Dict[int, float] = {start_wp_id: 0.0}

        while open_heap:
            _, g, curr, curr_yaw, path = heapq.heappop(open_heap)
            if curr == goal_wp_id:
                self.active_astar_path = path
                return path

            wcurr = self.waypoints[curr]
            for nb, weight in self.adjacency.get(curr, {}).items():
                if nb not in self.waypoints:
                    continue
                wnb = self.waypoints[nb]
                edge_yaw = math.atan2(wnb.y - wcurr.y, wnb.x - wcurr.x)
                dyaw_step = abs((edge_yaw - curr_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                dyaw_lane = abs((edge_yaw - wnb.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
                turn_penalty = 4.5 * dyaw_step + (18.0 if dyaw_lane > math.radians(125.0) else 0.0)
                hazard_penalty = 500.0 if self.is_in_hazard_zone(wnb.x, wnb.y) else 0.0
                ng = g + weight + turn_penalty + hazard_penalty
                if ng < best_g.get(nb, float("inf")):
                    best_g[nb] = ng
                    heapq.heappush(open_heap, (ng + heuristic(nb), ng, nb, edge_yaw, path + [nb]))

        return []

    def render_map_panel(
        self,
        width: int,
        height: int,
        agent_x: float,
        agent_y: float,
        agent_yaw_rad: float,
        bird_eye_bgr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        canvas = np.full((height, width, 3), (18, 22, 28), dtype=np.uint8)

        scale = 3.2
        cx = int(width * 0.42)
        cy = int(height * 0.56)

        def world_to_px(wx: float, wy: float) -> Tuple[int, int]:
            px = int(cx + (wx - agent_x) * scale)
            py = int(cy - (wy - agent_y) * scale)
            return px, py

        # 1. Metric grid (every 10m)
        grid_step_m = 10.0
        for gx in range(-14, 15):
            wx = math.floor(agent_x / grid_step_m) * grid_step_m + gx * grid_step_m
            px, _ = world_to_px(wx, agent_y)
            if 0 <= px < width:
                cv2.line(canvas, (px, 0), (px, height), (32, 38, 46), 1)
        for gy in range(-14, 15):
            wy = math.floor(agent_y / grid_step_m) * grid_step_m + gy * grid_step_m
            _, py = world_to_px(agent_x, wy)
            if 0 <= py < height:
                cv2.line(canvas, (0, py), (width, py), (32, 38, 46), 1)

        # 2. Draw Completed Inner Exploration Circles + Active Exploration Circle around ORIGIN(0,0)
        orig_px, orig_py = world_to_px(0.0, 0.0)
        for comp_r in self.completed_radii:
            cv2.circle(canvas, (orig_px, orig_py), int(comp_r * scale), (50, 120, 60), 1, cv2.LINE_AA)

        active_r_px = int(self.current_radius_m * scale)
        cv2.circle(canvas, (orig_px, orig_py), active_r_px, (0, 200, 255), 2, cv2.LINE_AA)

        # 3. Draw Hazard Zones (Red Keep-Out Circles)
        for hz in self.hazard_zones.values():
            hpx, hpy = world_to_px(hz.x, hz.y)
            hr_px = max(6, int(hz.radius_m * scale))
            if -hr_px <= hpx < width + hr_px and -hr_px <= hpy < height + hr_px:
                cv2.circle(canvas, (hpx, hpy), hr_px, (45, 45, 220), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"HAZARD#{hz.hazard_id}", (hpx - 22, hpy - hr_px - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 255), 1, cv2.LINE_AA)

        # 4. Draw Safe Anchor Point
        sax, say = world_to_px(self.safe_anchor_pose[0], self.safe_anchor_pose[1])
        if 0 <= sax < width and 0 <= say < height:
            cv2.circle(canvas, (sax, say), 7, (255, 200, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, "SAFE-ANCHOR", (sax + 8, say + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 210, 50), 1, cv2.LINE_AA)

        # 5. 10m Hot-Tier circle around agent
        hot_r_px = int(self.hot_cache_radius_m * scale)
        cv2.circle(canvas, (cx, cy), hot_r_px, (50, 95, 60), 1, cv2.LINE_AA)

        # 6. Waypoint Graph Edges
        for u, nbrs in self.adjacency.items():
            if u not in self.waypoints:
                continue
            wu = self.waypoints[u]
            pu = world_to_px(wu.x, wu.y)
            for v in nbrs:
                if v > u and v in self.waypoints:
                    wv = self.waypoints[v]
                    pv = world_to_px(wv.x, wv.y)
                    is_loop = abs(u - v) > 2
                    col = (255, 220, 0) if is_loop else (100, 180, 120)
                    cv2.line(canvas, pu, pv, col, 2 if is_loop else 1, cv2.LINE_AA)

        # 7. Active A* Homing Route
        if len(self.active_astar_path) >= 2:
            for i in range(len(self.active_astar_path) - 1):
                u = self.active_astar_path[i]
                v = self.active_astar_path[i + 1]
                if u in self.waypoints and v in self.waypoints:
                    pu = world_to_px(self.waypoints[u].x, self.waypoints[u].y)
                    pv = world_to_px(self.waypoints[v].x, self.waypoints[v].y)
                    cv2.line(canvas, pu, pv, (255, 80, 255), 3, cv2.LINE_AA)

        # 8. Draw Logged Branches
        for br in self.all_branches.values():
            ox, oy = world_to_px(br.origin_x, br.origin_y)
            bx, by = world_to_px(br.frontier_x, br.frontier_y)
            if br.status_code == 0:
                b_col = (255, 240, 0)
                tag = f"B#{br.branch_id}:OPEN"
            elif br.status_code == 3:
                b_col = (0, 180, 255)
                tag = f"B#{br.branch_id}:BORDER"
            elif br.status_code == 1:
                b_col = (70, 180, 90)
                tag = f"B#{br.branch_id}:VISITED"
            else:
                b_col = (100, 100, 100)
                tag = f"B#{br.branch_id}:PRUNED"

            cv2.line(canvas, (ox, oy), (bx, by), b_col, 2 if br.status_code in (0, 3) else 1, cv2.LINE_AA)
            if 0 <= bx < width and 0 <= by < height:
                pts = np.array([[bx, by - 5], [bx + 5, by], [bx, by + 5], [bx - 5, by]], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], b_col)
                if br.status_code in (0, 3):
                    cv2.putText(canvas, tag, (bx + 6, by + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, b_col, 1, cv2.LINE_AA)

        # 9. Waypoint Nodes
        for wp_id, wp in self.waypoints.items():
            px, py = world_to_px(wp.x, wp.y)
            if 0 <= px < width and 0 <= py < height:
                if wp_id == 0:
                    cv2.circle(canvas, (px, py), 6, (0, 215, 255), -1, cv2.LINE_AA)
                    cv2.putText(canvas, "ORIGIN(0,0)", (px + 7, py - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 215, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px, py), 3, (120, 230, 140), -1, cv2.LINE_AA)

        # 10. Decoupled DINOv2 Memory Objects (with screen-space label de-cluttering)
        drawn_label_pts: List[Tuple[int, int]] = []
        sorted_objs = sorted(
            self.objects.values(),
            key=lambda o: (1 if o.label in ("traffic light", "stop sign") else 0, o.views),
            reverse=True,
        )
        for obj in sorted_objs:
            if obj.label == "road_hazard":
                continue
            ox, oy = world_to_px(obj.x, obj.y)
            if 0 <= ox < width and 0 <= oy < height:
                dot_col = (0, 215, 255) if obj.label in ("traffic light", "stop sign") else (70, 130, 255)
                cv2.circle(canvas, (ox, oy), 4, dot_col, -1, cv2.LINE_AA)
                if all(abs(ox - lx) > 58 or abs(oy - ly) > 15 for lx, ly in drawn_label_pts):
                    drawn_label_pts.append((ox, oy))
                    cv2.putText(
                        canvas,
                        f"#{obj.obj_id}:{obj.label}(x{obj.views})",
                        (ox + 5, oy - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.33,
                        (170, 205, 255),
                        1,
                        cv2.LINE_AA,
                    )

        # 11. Agent Heading Arrow + 110-deg Camera FOV Cone
        fov_len = 32
        for sign in (-1, +1):
            ang = agent_yaw_rad + sign * math.radians(55.0)
            fx = int(cx + fov_len * math.cos(ang))
            fy = int(cy - fov_len * math.sin(ang))
            cv2.line(canvas, (cx, cy), (fx, fy), (90, 190, 255), 1, cv2.LINE_AA)

        hx = int(cx + 15 * math.cos(agent_yaw_rad))
        hy = int(cy - 15 * math.sin(agent_yaw_rad))
        cv2.arrowedLine(canvas, (cx, cy), (hx, hy), (0, 255, 180), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(canvas, (cx, cy), 5, (0, 255, 180), -1, cv2.LINE_AA)

        # 12. Bird's-Eye PiP
        if bird_eye_bgr is not None:
            pip_w = int(width * 0.34)
            pip_h = int(height * 0.36)
            pip = cv2.resize(bird_eye_bgr, (pip_w, pip_h))
            x0 = width - pip_w - 8
            y0 = height - pip_h - 8
            canvas[y0:y0 + pip_h, x0:x0 + pip_w] = pip
            cv2.rectangle(canvas, (x0, y0), (x0 + pip_w, y0 + pip_h), (255, 190, 60), 1)
            cv2.putText(canvas, "Bird's-Eye Cam", (x0 + 6, y0 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 120), 1, cv2.LINE_AA)

        return canvas
