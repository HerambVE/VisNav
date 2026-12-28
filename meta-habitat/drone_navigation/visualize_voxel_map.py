import os
import numpy as np
import plotly.graph_objects as go

INPUT = "drone_navigation/output/drone_voxel_map.npz"
OUTPUT = "drone_navigation/output/drone_voxel_map.html"

data = np.load(INPUT)

occupied = data["occupied_indices"]
scene_min = data["scene_min"]
voxel_size = float(data["voxel_size"])

# Convert voxel indices to their center coordinates
centers = scene_min + (occupied + 0.5) * voxel_size

x, y, z = centers.T

fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=x,
    y=y,
    z=z,
    mode="markers",
    name="Observed occupied",
    marker=dict(
        size=2.5,
        color="red",
        opacity=0.85
    )
))

fig.update_layout(
    title="VisNav - Drone 3D Occupancy Map",
    scene=dict(
        xaxis_title="X (meters)",
        yaxis_title="Y - Height (meters)",
        zaxis_title="Z (meters)",
        aspectmode="data",
        bgcolor="rgb(20,25,35)"
    ),
    paper_bgcolor="rgb(20,25,35)",
    font=dict(color="white"),
    margin=dict(l=0, r=0, b=0, t=45)
)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
fig.write_html(OUTPUT, include_plotlyjs=True)

print("3D Voxel Visualization created!")
print("Occupied voxels:", len(occupied))
print("Output:", OUTPUT)
