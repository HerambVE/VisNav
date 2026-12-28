"""Print the headline numbers stored in each run's map database."""
import math
import sqlite3
from pathlib import Path

for db in sorted(Path(__file__).parent.glob("*/map.db")):
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    points = conn.execute("SELECT x, y FROM waypoints ORDER BY wp_id").fetchall()
    path_m = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    objects, sightings = conn.execute("SELECT COUNT(*), SUM(views) FROM objects").fetchone()
    junctions = conn.execute("SELECT COUNT(DISTINCT junction_id) FROM junction_branches").fetchone()[0]
    print(f"{db.parent.name}: {path_m:.0f} m between waypoints, {len(points)} waypoints, "
          f"{objects} objects from {sightings} sightings, {junctions} junctions")
    conn.close()
