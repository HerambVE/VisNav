import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))
from dsptm_memory import DSPTMMemory, HazardZone


def unit(index):
    vector = np.zeros(384, dtype=np.float32)
    vector[index] = 1.0
    return vector


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "map.db")
        self.memory = self.open_memory()

    def open_memory(self):
        memory = DSPTMMemory(self.db)
        self.addCleanup(memory.conn.close)
        return memory

    def add(self, index, x, y, yaw=0.0):
        return self.memory.update_waypoint(index, x, y, yaw, unit(index))

    def test_map_survives_restart(self):
        for i in range(4):
            self.add(i, i * 5.0, 0.0)
        reloaded = self.open_memory()
        self.assertEqual(len(reloaded.waypoints), 4)
        self.assertEqual(reloaded.adjacency, self.memory.adjacency)

    def test_astar_avoids_hazard(self):
        for i, (x, y) in enumerate([(0, 0), (10, 0), (20, 0), (10, 8)]):
            self.add(i, x, y)
        self.memory.adjacency = {i: {} for i in range(4)}
        for a, b in [(0, 1), (1, 2), (0, 3), (3, 2)]:
            wa, wb = self.memory.waypoints[a], self.memory.waypoints[b]
            self.memory._add_edge(a, b, math.hypot(wa.x - wb.x, wa.y - wb.y))
        self.assertEqual(self.memory.plan_astar_path(0, 2), [0, 1, 2])
        self.memory.hazard_zones[1] = HazardZone(1, 10.0, 0.0, 3.0, "test")
        self.assertEqual(self.memory.plan_astar_path(0, 2), [0, 3, 2])

    def test_loop_closure_corrects_drift(self):
        for i in range(8):
            self.add(i, i * 5.0, 0.0)
        _, pose = self.memory.update_waypoint(8, 2.0, 1.0, 0.0, unit(0))
        self.assertEqual(self.memory.loop_closures, 1)
        self.assertAlmostEqual(pose[0], 0.7)
        self.assertAlmostEqual(pose[1], 0.35)

    def test_repeat_landmark_is_merged(self):
        self.add(0, 0.0, 0.0)
        for x in (5.0, 5.2):
            self.memory.observe_object("bench", x, 1.0, 0.0, unit(3), 0.0, 0.0)
        self.assertEqual(len(self.memory.objects), 1)
        self.assertEqual(next(iter(self.memory.objects.values())).views, 2)


if __name__ == "__main__":
    unittest.main()
