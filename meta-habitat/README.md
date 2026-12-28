# Meta Habitat – Visual Navigation

**Author:** Komal Teli  
**Mentor:** Amit Deshmukh

## Project Overview
Meta Habitat is the Habitat simulation workstream of the VisNav project. It uses Habitat-Sim for RGB-D image capture and YOLOv8n for multi-view object detection.

## Implemented Features
- Habitat-Sim 0.3.3 setup.
- RGB-D camera configuration (640 × 640).
- 71 precomputed 3D viewpoints.
- Four camera orientations per viewpoint.
- YOLOv8n object detection.
- Annotated image generation.
- JSON detection report.

## Experiment Results

| Metric | Result |
|---|---:|
| 3D viewpoints | 71 |
| Camera orientations | 4 |
| Total views processed | 284 |
| Views with detections | 140 |
| Predicted object classes | 32 |
| Total predictions | 402 |
| Annotated images | 140 |

## Top Detected Objects

| Object | Predictions |
|---|---:|
| Chair | 81 |
| Potted plant | 65 |
| Couch | 54 |
| Vase | 40 |
| TV | 38 |
| Dining table | 38 |
| Bed | 31 |

Note: YOLO predictions may include false positives and are not manually verified unique objects.

## Technologies
- Python 3.9
- Habitat-Sim 0.3.3
- NumPy
- OpenCV 4.11.0
- Ultralytics YOLO 8.4.215
- Pillow
- NVIDIA L4 GPU

## Output Files
- `output/rgb.png` – RGB image.
- `output/depth.npy` – Depth data.
- `output/depth_preview.png` – Depth visualization.
- `output/detections/` – Annotated detection images.
- `output/detection_report.json` – Detection report.

## Current Status

### Completed
- Habitat simulation setup.
- RGB-D capture.
- Multi-view object detection.
- Detection image and JSON report generation.

### Planned
- 3D object localization.
- Depth-assisted position estimation.
- Obstacle representation and avoidance.
- Navigation path planning.
- Performance evaluation.

## Limitations
- Object detections are currently 2D predictions.
- Predictions have not been manually validated.
- Autonomous navigation and obstacle avoidance are not yet implemented.

## Project Context
Meta Habitat and CARLA are two separate simulation workstreams within the larger VisNav project

The drone voxel-map scripts are in `drone_navigation/`. Run them from this folder.
