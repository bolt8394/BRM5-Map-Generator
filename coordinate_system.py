"""Y-up, right-handed world convention and conversion to the renderer's frame.

World (Studio) frame : X right, Y UP, Z toward the viewer.  Right-handed.
Render frame (matplotlib): X right, Y into the screen, Z UP.  Right-handed.

The mapping render = (x, -z, y) is a proper rotation (det = +1), so no mirroring
is introduced and a shape is displayed with the same handedness as in the world.
"""
from __future__ import annotations

import numpy as np

AXIS_NAMES = ("X", "Y", "Z")
UP_AXIS = 1  # index of the vertical axis in world space
UP_VECTOR = np.array([0.0, 1.0, 0.0])
GROUND_PLANE_AXES = (0, 2)  # the ground is the XZ plane

_WORLD_TO_RENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
)
_RENDER_TO_WORLD = _WORLD_TO_RENDER.T


def world_to_render(points) -> np.ndarray:
    """Convert world points (…,3) to the renderer's Z-up frame."""
    return np.asarray(points, dtype=float) @ _WORLD_TO_RENDER.T


def render_to_world(points) -> np.ndarray:
    return np.asarray(points, dtype=float) @ _RENDER_TO_WORLD.T


def is_right_handed(matrix) -> bool:
    return float(np.linalg.det(np.asarray(matrix, dtype=float))) > 0


def world_render_matrix() -> np.ndarray:
    return _WORLD_TO_RENDER.copy()
