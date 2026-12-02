"""
Record the examples for the docs, into `docs/assets/`. Usage: `python docs/record.py`

- `examples/rays.py`, run there: `rays.png`, its frame, and `rays.json`,
  its shapes as data for its WASM twin, with what it printed.
- `examples/ur10.py`: `ur10.json`, its plan as data for its WASM twin, then
  with trimesh's `feat/pyg` branch `ur10.glb`, the plan as an animated glTF,
  and `ur10.webp`, that animation rendered.

Each json holds the sha256 of the example it records, which the docs check.
"""

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import BSpline
from trimesh.geometry import align_vectors
from trimesh.visual.material import PBRMaterial

assets, example = Path(__file__).parent / "assets", Path(__file__).parents[1] / "examples" / "ur10.py"
sys.path.insert(0, str(example.parent))
from rays import shapes  # noqa: E402
from ur10 import PlannableScene, ur10_scene  # noqa: E402

# examples/rays.py, run where its frame belongs, and its shapes with their face normals
rays = example.with_name("rays.py")
printed = subprocess.run(
    [sys.executable, rays], cwd=assets, capture_output=True, text=True, check=True
).stdout
meshes = [
    {
        "vertices": m.vertices.ravel().tolist(),
        "faces": m.faces.ravel().tolist(),
        "normals": m.face_normals.ravel().tolist(),
    }
    for m in shapes()
]
(assets / "rays.json").write_text(
    json.dumps({"meshes": meshes, "output": printed, "sha256": hashlib.sha256(rays.read_bytes()).hexdigest()})
)

robot, cubby, gripper, start, goal = ur10_scene()
scene = PlannableScene(robot, cubby, gripper, tool_link="tool0", joint_gap=3)
plan = scene.plan(np.linspace(start, goal, 6), clearance=0.025, smoothing=1e-4, waypoint_count=101)
poses = scene.forward(plan.path(np.linspace(0, 1, 101)))
tool, block = scene.links.index("tool0"), len(cubby) - 1
# where the fingers close: the block's center, carried by the tool from the goal
grip = np.linalg.inv(scene.forward(goal[None])[0, tool]) @ trimesh.transformations.translation_matrix(
    cubby[block].bounds.mean(axis=0)
)
path = (poses[:, tool] @ grip)[:, :3, 3]
# each waypoint's least distance, out to 10 cm
found = scene.measure(poses, 0.1)
clearance = np.full(101, 0.1)
np.minimum.at(clearance, found.pairs[:, 0] // scene.mesh_count, found.distances)
knots = np.concatenate([[0, 0, 0], np.linspace(0, 1, 4), [1, 1, 1]])
bend = np.diff(np.eye(6), 2, axis=0)
names = robot.actuated_joint_names
data = {
    "links": scene.links,
    "chain": [  # parent, child, which actuated joint turns it (or -1), origin, axis
        [
            scene.links.index(j.parent),
            scene.links.index(j.child),
            names.index(j.name) if j.name in names else -1,
            j.origin.ravel().tolist(),
            (j.axis if j.axis is not None else [0, 0, 0]).tolist(),
        ]
        for j in robot.robot.joints
    ],
    "hulls": [
        {"vertices": m.vertices.ravel().tolist(), "faces": m.faces.ravel().tolist()} for m in scene.meshes
    ],
    "mesh_link": scene.mesh_link.tolist(),
    "moved": scene.moved.astype(np.int64).tolist(),
    "pairs": scene.pairs.tolist(),
    "joint_link": scene.joint_link.tolist(),
    "limits": scene.limits.tolist(),
    "tool": tool,
    "block": block,
    "start": start.tolist(),
    "goal": goal.tolist(),
    "grip": grip.ravel().tolist(),
    "clearance": 0.025,
    "smoothing": 1e-4,
    "bend": (bend.T @ bend).ravel().tolist(),
    "weights": BSpline.design_matrix(np.linspace(0, 1, 101), knots, 3).toarray().ravel().tolist(),
    "checks": BSpline.design_matrix(np.linspace(0, 1, 2001), knots, 3).toarray().ravel().tolist(),
    "plan": {  # the plan as the demo plays it: link poses, where the fingers go, and how clear
        "poses": base64.b64encode(poses.astype(np.float32).tobytes()).decode(),
        "path": path.ravel().tolist(),
        "clearance": clearance.tolist(),
        "stats": {
            "ms": plan.seconds * 1e3,
            "evaluations": plan.evaluations,
            "rounds": plan.rounds,
            "pairs": 101 * len(scene.pairs),
            "checked": None if np.isinf(plan.checked) else plan.checked,
        },
    },
    # forward kinematics at three poses, for the demo's tests
    "reference": {
        "angles": (q := np.array([start, goal, (start + goal) / 3])).tolist(),
        "poses": scene.forward(q).ravel().tolist(),
    },
    "output": subprocess.run([sys.executable, example], capture_output=True, text=True, check=True).stdout,
    "sha256": hashlib.sha256(example.read_bytes()).hexdigest(),
}
(assets / "ur10.json").write_text(json.dumps(data, separators=(",", ":")))

# the same plan as an animated glTF: every link a node under the world,
# keyed at each waypoint there and back, carrying its collision meshes
from trimesh.scene.animation import Animation  # noqa: E402, trimesh's `feat/pyg` branch
from trimesh.scene.lighting import DirectionalLight  # noqa: E402

film = trimesh.Scene()


def look(mesh, color, **material):
    # a glTF material: satin unless told otherwise
    material = {"metallicFactor": 0.1, "roughnessFactor": 0.42, **material}
    mesh.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(baseColorFactor=color, **material))
    return mesh


for i, box in enumerate(cubby):  # frosted glass, but the block, which is hot
    hot = (
        {"emissiveFactor": [0.55, 0.08, 0.22]}
        if i == block
        else {"alphaMode": "BLEND", "roughnessFactor": 0.2}
    )
    look(box, [224, 40, 122, 255] if i == block else [168, 176, 184, 40], **hot)
    film.add_geometry(box, node_name="block" if i == block else f"cubby{i}")
graph = robot.collision_scene.graph
parts = [
    (
        graph.transforms.parents[n],
        graph.get(n, graph.transforms.parents[n])[0],
        robot.collision_scene.geometry[graph[n][1]],
    )
    for n in graph.nodes_geometry
] + [("tool0", np.eye(4), mesh) for mesh in gripper]
links = sorted({link for link, _, _ in parts})
for link in links:
    film.graph.update(frame_to=link, matrix=np.eye(4))
for i, (link, offset, mesh) in enumerate(parts):  # bone, and an ink gripper
    look(mesh, [216, 208, 194, 255] if link != "tool0" else [42, 40, 44, 255])
    film.add_geometry(mesh, node_name=f"{link}:{i}", parent_node_name=link, transform=offset)
# a key light from up front and to the side, aimed at the cubby
key = DirectionalLight(name="key", intensity=3.0)
film.graph[key.name] = align_vectors([0, 0, -1], [-0.5, 2.0, -2.6])
film.lights = [key]
line = trimesh.load_path(path)
line.colors = [[214, 36, 110, 255]]
film.add_geometry(line, node_name="path")
there = poses[:, [scene.links.index(link) for link in links]]
film.animations.append(
    Animation("plan", links, np.linspace(0, 6, 202), matrices=np.concatenate([there, there[::-1]]))
)
film.set_camera(angles=np.radians([70, 0, -35]), distance=2.1, center=[0.5, 0.0, 0.4])
film.animate(0.0)
film.export(assets / "ur10.glb")
film.render(assets / "ur10.webp", resolution=(1200, 675), fps=15, background=[13, 12, 11, 255])
