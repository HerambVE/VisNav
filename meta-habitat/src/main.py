"""
VisNav - Meta Habitat Multi-View Object Detection
"""

import os
import json
from collections import Counter

import cv2
import numpy as np
import habitat_sim
import magnum as mn
from PIL import Image

from object_detection import load_detector, detect_objects


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_DIR = os.path.expanduser("~/visnav/data/versioned_data/habitat_test_scenes")

SCENE_PATH = os.path.join(SCENE_DIR, "apartment_1.glb")
NAVMESH_PATH = os.path.join(SCENE_DIR, "apartment_1.navmesh")

VIEWPOINTS_PATH = os.path.expanduser(
    "~/visnav/output/distributed_viewpoints.npy"
)

OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
DETECTION_DIR = os.path.join(OUTPUT_DIR, "detections")

YAW_ANGLES = [0, 90, 180, 270]


def create_simulator():
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = SCENE_PATH

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [640, 640]
    rgb.position = mn.Vector3(0, 1.5, 0)
    rgb.hfov = mn.Deg(90)

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.resolution = [640, 640]
    depth.position = mn.Vector3(0, 1.5, 0)
    depth.hfov = mn.Deg(90)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth]

    sim = habitat_sim.Simulator(
        habitat_sim.Configuration(cfg, [agent_cfg])
    )

    if not sim.pathfinder.load_nav_mesh(NAVMESH_PATH):
        sim.close()
        raise RuntimeError("Navmesh loading failed")

    return sim


def main():
    print("VISNAV - META HABITAT MULTI-VIEW DETECTION")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DETECTION_DIR, exist_ok=True)

    if not os.path.isfile(SCENE_PATH):
        raise FileNotFoundError(SCENE_PATH)

    if not os.path.isfile(VIEWPOINTS_PATH):
        raise FileNotFoundError(VIEWPOINTS_PATH)

    viewpoints = np.load(VIEWPOINTS_PATH)
    print("Total viewpoints:", len(viewpoints))

    detector = load_detector()
    sim = create_simulator()

    all_detections = []
    object_counts = Counter()
    processed_views = 0

    try:
        agent = sim.initialize_agent(0)

        for point_index, point in enumerate(viewpoints):
            for yaw in YAW_ANGLES:
                state = habitat_sim.AgentState()
                state.position = mn.Vector3(*map(float, point))

                rotation = mn.Quaternion.rotation(
                    mn.Deg(float(yaw)),
                    mn.Vector3.y_axis()
                )

                state.rotation = list(rotation.vector) + [rotation.scalar]
                agent.set_state(state)

                observations = sim.get_sensor_observations()

                rgb_image = observations["rgb"][:, :, :3]
                depth_image = observations["depth"].astype(np.float32)

                if point_index == 0 and yaw == 0:
                    Image.fromarray(rgb_image).save(
                        os.path.join(OUTPUT_DIR, "rgb.png")
                    )
                    np.save(
                        os.path.join(OUTPUT_DIR, "depth.npy"),
                        depth_image
                    )

                    valid = np.isfinite(depth_image) & (depth_image > 0)
                    preview = np.zeros(depth_image.shape, dtype=np.uint8)
                    preview[valid] = (
                        np.clip(depth_image[valid], 0, 10) * 25.5
                    ).astype(np.uint8)

                    Image.fromarray(preview).save(
                        os.path.join(OUTPUT_DIR, "depth_preview.png")
                    )

                detections, annotated = detect_objects(
                    rgb_image, detector
                )

                height, width = depth_image.shape
                fx = width / 2.0
                fy = height / 2.0
                cx = width / 2.0
                cy = height / 2.0

                for item in detections:
                    x1, y1, x2, y2 = item["bbox"]

                    # Use the central part of the bounding box.
                    bw = max(1, int(x2 - x1))
                    bh = max(1, int(y2 - y1))
                    px = int((x1 + x2) / 2)
                    py = int((y1 + y2) / 2)

                    rx = max(1, int(bw * 0.1))
                    ry = max(1, int(bh * 0.1))

                    x_start = max(0, px - rx)
                    x_end = min(width, px + rx + 1)
                    y_start = max(0, py - ry)
                    y_end = min(height, py + ry + 1)

                    patch = depth_image[y_start:y_end, x_start:x_end]
                    valid_depth = patch[
                        np.isfinite(patch) & (patch > 0)
                    ]

                    if valid_depth.size:
                        depth_m = float(np.median(valid_depth))
                        cam_x = (px - cx) * depth_m / fx
                        cam_y = -(py - cy) * depth_m / fy
                        cam_z = -depth_m

                        item["camera_coordinates_m"] = {
                            "x": round(cam_x, 3),
                            "y": round(cam_y, 3),
                            "z": round(cam_z, 3)
                        }

                        angle = np.radians(float(yaw))
                        cos_a = np.cos(angle)
                        sin_a = np.sin(angle)

                        world_x = float(point[0]) + cos_a * cam_x + sin_a * cam_z
                        world_y = float(point[1]) + 1.5 + cam_y
                        world_z = float(point[2]) - sin_a * cam_x + cos_a * cam_z

                        item["world_coordinates_m"] = {
                            "x": round(float(world_x), 3),
                            "y": round(float(world_y), 3),
                            "z": round(float(world_z), 3)
                        }
                    else:
                        item["camera_coordinates_m"] = None
                        item["world_coordinates_m"] = None

                processed_views += 1

                if detections:
                    image_name = f"view_{point_index:03d}_yaw_{yaw}.jpg"
                    cv2.imwrite(
                        os.path.join(DETECTION_DIR, image_name),
                        annotated
                    )

                    for item in detections:
                        object_counts[item["label"]] += 1

                    all_detections.append({
                        "viewpoint": point_index,
                        "yaw_degrees": yaw,
                        "image": image_name,
                        "objects": detections
                    })

                if processed_views % 20 == 0:
                    print(
                        f"Processed {processed_views} views; "
                        f"detection views: {len(all_detections)}"
                    )

        report_path = os.path.join(
            OUTPUT_DIR, "detection_report.json"
        )

        with open(report_path, "w") as file:
            json.dump({
                "total_viewpoints": len(viewpoints),
                "directions_per_viewpoint": len(YAW_ANGLES),
                "total_views_processed": processed_views,
                "views_with_detections": len(all_detections),
                "object_counts": dict(object_counts),
                "coordinate_frame": "camera",
                "coordinate_units": "meters",
                "detections": all_detections
            }, file, indent=4)

        print("\nMULTI-VIEW DETECTION COMPLETED")
        print("Views processed:", processed_views)
        print("Views with detections:", len(all_detections))
        print("Detected objects:", dict(object_counts))
        print("Detection images:", DETECTION_DIR)
        print("Report:", report_path)

    finally:
        sim.close()


if __name__ == "__main__":
    main()
