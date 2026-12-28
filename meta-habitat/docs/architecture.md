# VisNav – Meta Habitat Architecture

## 1. Project Overview

Meta Habitat is the Habitat simulation workstream of the larger VisNav project. It focuses on RGB-D perception, multi-view object detection, and the development of visual navigation capabilities.

## 2. System Architecture

The planned system pipeline consists of:

1. Habitat Simulator – Provides the simulated indoor environment.
2. RGB-D Camera – Captures RGB images and depth observations.
3. Multi-View Perception – Processes observations from multiple viewpoints and camera orientations.
4. Object Detection – Uses YOLOv8n to identify objects in RGB images.
5. 3D Object Localization – Uses depth information to estimate object positions in 3D space.
6. Navigation Planning – Plans routes toward selected targets.
7. Obstacle Avoidance – Identifies obstacles and plans collision-free movement.
8. Evaluation – Measures detection and navigation performance.

## 3. Implemented Components

- Habitat-Sim 0.3.3 environment setup.
- RGB-D camera configuration at 640 × 640 resolution.
- 71 precomputed 3D viewpoints.
- Four camera orientations per viewpoint.
- Multi-view RGB-D observation capture.
- YOLOv8n object detection.
- Annotated detection image generation.
- JSON detection report generation.

## 4. Experiment Results

| Metric | Result |
|---|---:|
| 3D viewpoints | 71 |
| Camera orientations | 4 |
| Total views processed | 284 |
| Views with detections | 140 |
| Total object predictions | 402 |
| Predicted object classes | 32 |

Note: Object predictions are not yet manually validated or deduplicated across views.

## 5. Planned Development

- Depth-assisted 3D object localization.
- Target selection and recognition.
- Obstacle representation.
- Visual navigation and path planning.
- Obstacle avoidance.
- Navigation performance evaluation.
- Integration with the CARLA workstream.

## 6. Current Limitations

- Object detection currently produces 2D bounding-box predictions.
- Object positions are not yet estimated in 3D.
- Navigation planning is not implemented.
- Obstacle avoidance is not implemented.
- Autonomous drone navigation has not been implemented.

## 7. VisNav Project Context

VisNav contains two separate simulation workstreams:

- Meta Habitat – Indoor simulation, RGB-D perception, and multi-view object detection.
- CARLA – Vehicle simulation and its associated development work.

Both workstreams contribute to the larger VisNav visual navigation project. Their integration will be developed in future stages.
