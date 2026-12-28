# VisNav: visual navigation in simulation

An internship project on navigating with cameras instead of LiDAR or GPS. The main part is a car that drives itself through a simulated city in [CARLA](https://carla.org/), building a map as it goes.

![Four-panel demo: detections, stereo depth, chase view and live map](docs/demo.gif)

*Top: object detection and stereo depth. Bottom: chase camera and the map being built. Recorded before some components were renamed, so a few on-screen labels differ from the code.*

## Project parts

| Folder | What it does | Author |
| --- | --- | --- |
| [`carla/`](carla) | Camera-based driving agent: perception, mapping, planning and control | [HerambVE](https://github.com/HerambVE) |
| [`meta-habitat/`](meta-habitat) | Indoor RGB-D capture, multi-view object detection, 3D object positions and a voxel map | Komal Teli |
| [`prototype/`](prototype) | First webcam prototype: detection, segmentation and monocular depth | [HerambVE](https://github.com/HerambVE) |

**Mentor:** Amit Deshmukh

## How the CARLA agent works

1. **Perceive:** two front cameras give metric depth through OpenCV stereo matching. The agent finds the drivable road, lane markings and curbs, and pretrained YOLO11n detects vehicles, people and traffic lights.
2. **Remember:** waypoints, junctions and landmarks are saved in SQLite and reloaded on the next run. DINOv2 image embeddings help recognise landmarks seen before.
3. **Decide:** an explorer picks which road to take at junctions. A heading-aware A* planner finds the route back to the start.
4. **Drive:** pure-pursuit steering and a PID speed controller drive the car. A browser dashboard shows the live view and allows manual control.

| File | Contents |
| --- | --- |
| `carla/surveillance_view.py` | Entry point, sensors, odometry, control loop, dashboard |
| `carla/stereo_depth.py` | Depth, road and lane detection, steering targets |
| `carla/perception_dino.py` | Detection, tracking, image embeddings |
| `carla/dsptm_memory.py` | Persistent map, exploration, A* |

## Recorded results

Distances come from the car's own odometry, and times are simulated.

| Run | Time | Distance | Result |
| --- | ---: | ---: | --- |
| Longest drive | 150 s | 497 m | 137 waypoints and 318 objects saved |
| Short drive | 60 s | 215 m | 59 waypoints and 106 objects saved |
| Drive with a saved map | 80 s | 225 m | 32 loop closures on a route it had driven before |

Videos, map databases and known issues are in [`results/`](results).

## Run it

You need Linux, an NVIDIA GPU, Python 3.10 and CARLA 0.9.15.

```bash
cd carla
python3 -m venv venv
venv/bin/pip install -r requirements.txt
export CARLA_ROOT=/path/to/carla

bash run.sh --live                          # dashboard at http://localhost:8080
bash run.sh --duration 20 --algo tremaux    # record a 20-second run
```

`run.sh` starts CARLA if it is not running, and removes any `carla` package from the system Python to avoid a version clash. `--algo` accepts `circle_dfs`, `tremaux` or `yamauchi`. Add `--reset-db` to start with an empty map.

The dashboard has no login and listens on all network interfaces, so run it only on a trusted network or behind a firewall.

The tests cover stereo depth, steering, object tracking, the saved map and A*. They do not need CARLA:

```bash
python -m unittest discover -s tests -v
```

For the other parts, see [`meta-habitat/README.md`](meta-habitat/README.md), or run `python navigation.py` inside `prototype/` after installing its requirements.

## Limitations

- This is simulation only. Speed, one yaw-rate input, pitch and roll come from CARLA's true vehicle state.
- Depth, position and detection accuracy have not been measured against ground truth.
- The other cars in the demo are parked, so behaviour around moving traffic is untested.
- The object tracker reacts slowly: in a synthetic test at 15 FPS, it reached about 80% of a car's true speed after 5 seconds.
- Exploration is unfinished: in the recorded run, the car did not get back to the junction it was heading for.
- The map can store the same landmark more than once, especially traffic lights.
- A red light is treated as cleared after 65 frames, about 4 seconds.

## Built with

CARLA, Habitat-Sim, OpenCV, PyTorch, Ultralytics YOLO, DINOv2, NumPy and SQLite. The lane blending and lead-car following take ideas from openpilot, and the box matching from ByteTrack.
