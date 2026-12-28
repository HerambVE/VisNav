import os
import numpy as np
import open3d as o3d

INPUT = "output/apartment_multi_view_v4.ply"
OUTPUT = "drone_navigation/output/drone_voxel_map.npz"

VOXEL_SIZE = 0.10  # 10 cm

# Full apartment scene bounds (X, Y, Z)
scene_min = np.array([-0.960305, -1.80025, -2.59948])
scene_max = np.array([ 6.94256,   2.7438,   8.14176])

pcd = o3d.io.read_point_cloud(INPUT)
points = np.asarray(pcd.points)

if len(points) == 0:
    raise RuntimeError("Point cloud is empty")

# Keep points inside scene bounds
valid = np.all((points >= scene_min) & (points <= scene_max), axis=1)
points = points[valid]

grid_shape = np.ceil(
    (scene_max - scene_min) / VOXEL_SIZE
).astype(int)

indices = np.floor(
    (points - scene_min) / VOXEL_SIZE
).astype(int)

indices = np.clip(indices, 0, grid_shape - 1)
occupied = np.unique(indices, axis=0)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

np.savez_compressed(
    OUTPUT,
    occupied_indices=occupied,
    scene_min=scene_min,
    scene_max=scene_max,
    voxel_size=VOXEL_SIZE,
    grid_shape=grid_shape
)

print("\nVISNAV DRONE VOXEL MAP")
print("Input points:", len(points))
print("Voxel size:", VOXEL_SIZE, "meters")
print("Grid shape (X,Y,Z):", grid_shape)
print("Occupied voxels:", len(occupied))
print("Unknown voxels:", int(np.prod(grid_shape) - len(occupied)))
print("Saved:", OUTPUT)
print("Note: Unknown voxels are NOT confirmed free space.")
