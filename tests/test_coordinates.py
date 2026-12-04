import numpy as np
import pytest

from coordinate_system import is_right_handed, render_to_world, world_render_matrix, world_to_render
from geometry import unrotated_bounds, wedge_mesh
from preview import bbox_edges, draw_scene, ground_grid_lines, nice_step
from model import Model, resolve_model
from matplotlib.figure import Figure


def test_positive_y_is_up_in_render_frame():
    assert np.allclose(world_to_render([0, 1, 0]), [0, 0, 1])  # renderer's vertical axis


def test_x_unchanged_and_z_toward_viewer():
    assert np.allclose(world_to_render([1, 0, 0]), [1, 0, 0])
    assert np.allclose(world_to_render([0, 0, 1]), [0, -1, 0])


def test_conversion_is_a_proper_rotation_not_a_mirror():
    assert is_right_handed(world_render_matrix())
    # handedness preserved: x cross y = z in both frames
    x, y, z = (world_to_render(v) for v in np.eye(3))
    assert np.allclose(np.cross(x, y), z)


def test_round_trip():
    pts = np.random.default_rng(1).normal(size=(10, 3))
    assert np.allclose(render_to_world(world_to_render(pts)), pts)


def test_ground_grid_is_in_xz_plane_at_constant_y():
    lines = np.array(ground_grid_lines((-3, 0, -4), (5, 9, 6), y_level=2.0, step=1.0), dtype=float)
    assert np.allclose(lines[:, :, 1], 2.0)  # every vertex has world y = 2
    r = world_to_render(lines.reshape(-1, 3))
    assert np.allclose(r[:, 2], 2.0)  # and is horizontal in the renderer (constant up-coordinate)


def test_bbox_edges_count():
    assert len(bbox_edges((0, 0, 0), (1, 2, 3))) == 12


def test_nice_step_is_round():
    assert nice_step(10) == 1.0
    assert nice_step(95) in (10.0,)


def test_preview_axes_use_y_up():
    m = Model()
    m.add("cuboid", size=(2, 10, 2), position=(0, 5, 0))  # world y from 0 to 10
    fig = Figure()
    ax = fig.add_subplot(111, projection="3d")
    draw_scene(ax, resolve_model(m), keep_view=False)
    assert ax.get_zlabel() == "Y (up)"
    lo, hi = ax.get_zlim()
    assert lo <= 0 and hi >= 10
    assert ax.get_xlabel() == "X" and "Z" in ax.get_ylabel()


def test_preview_has_equal_axis_proportions():
    m = Model()
    m.add("cuboid", size=(2, 2, 2), position=(0, 1, 0))
    fig = Figure()
    ax = fig.add_subplot(111, projection="3d")
    draw_scene(ax, resolve_model(m), keep_view=False)
    aspect = np.asarray(ax.get_box_aspect())
    assert np.allclose(aspect / aspect[0], 1.0)  # equal proportions on all three axes


def test_spec_wedge_bounding_box_example():
    lo, hi = unrotated_bounds((10, 5, 20), (4, 2, 6))
    assert list(lo) == [8, 4, 17] and list(hi) == [12, 6, 23]
    verts = wedge_mesh((4, 2, 6)).vertices + np.array([10, 5, 20])
    assert np.allclose(verts.min(axis=0), [8, 4, 17])
    assert np.allclose(verts.max(axis=0), [12, 6, 23])
