import numpy as np
import pytest

from config import AppConfig
from geometry import cuboid_mesh, local_mesh, wedge_mesh, world_mesh
from rotation import axis_rotation, euler_to_matrix


def test_cuboid_dimensions_and_volume():
    mesh = cuboid_mesh((4, 2, 6))
    lo, hi = mesh.bounds()
    assert np.allclose(hi - lo, [4, 2, 6])
    assert np.allclose((lo + hi) / 2, 0)
    assert mesh.volume() == pytest.approx(48)
    assert len(mesh.vertices) == 8 and mesh.quad_face_count() == 6


def test_wedge_is_real_wedge_geometry_not_a_box():
    mesh = wedge_mesh((4, 2, 6))
    assert len(mesh.vertices) == 6  # a box would have 8
    assert mesh.triangle_face_count() == 2 and mesh.quad_face_count() == 3
    assert mesh.volume() == pytest.approx(4 * 2 * 6 / 2)  # half of the box


def test_wedge_fills_its_bounding_box_centred_on_origin():
    lo, hi = wedge_mesh((4, 2, 6)).bounds()
    assert np.allclose(lo, [-2, -1, -3]) and np.allclose(hi, [2, 1, 3])


def test_wedge_centroid_differs_from_bounding_box_centre():
    mesh = wedge_mesh((4, 2, 6))
    assert not np.allclose(mesh.vertices.mean(axis=0), 0)


@pytest.mark.parametrize(
    "side,axis,sign",
    [("+z", 2, 1), ("-z", 2, -1), ("+x", 0, 1), ("-x", 0, -1)],
)
def test_wedge_slope_orientation(side, axis, sign):
    v = wedge_mesh((4, 2, 4), side).vertices
    top = v[v[:, 1] > 0]  # the top edge of the wedge
    assert len(top) == 2
    assert np.allclose(top[:, axis], sign * (2.0))  # top edge sits on the high side only


@pytest.mark.parametrize("kind", ["cuboid", "wedge"])
def test_face_normals_point_outward(kind):
    mesh = local_mesh(kind, (3, 2, 5))
    centroid = mesh.vertices.mean(axis=0)
    for poly in mesh.polygons():
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        assert np.dot(n, poly.mean(axis=0) - centroid) > 0


@pytest.mark.parametrize("kind", ["cuboid", "wedge"])
def test_rotation_is_about_the_bounding_box_centre(kind):
    pos = np.array([10.0, 5.0, 20.0])
    m = euler_to_matrix(30, 50, 70)
    local = local_mesh(kind, (4, 2, 6))
    world = world_mesh(kind, (4, 2, 6), pos, m)
    # the local origin (bbox centre) maps exactly to the position
    assert np.allclose(m @ np.zeros(3) + pos, pos)
    # distances from the pivot are preserved by the rotation
    assert np.allclose(np.linalg.norm(world.vertices - pos, axis=1), np.linalg.norm(local.vertices, axis=1))
    assert world.volume() == pytest.approx(local.volume())


def test_cuboid_centre_stays_at_position_after_rotation():
    pos = np.array([1.0, 2.0, 3.0])
    world = world_mesh("cuboid", (4, 2, 6), pos, euler_to_matrix(33, 44, 55))
    assert np.allclose(world.vertices.mean(axis=0), pos)


def test_quarter_turn_swaps_extents():
    world = world_mesh("wedge", (4, 2, 6), (10, 5, 20), axis_rotation("y", 90))
    lo, hi = world.bounds()
    assert np.allclose(hi - lo, [6, 2, 4]) and np.allclose((lo + hi) / 2, [10, 5, 20])


def test_wedge_high_side_comes_from_config(sample_model):
    from model import resolve_model

    sample_model.config.wedge.high_side = "-z"
    wedge = [r for r in resolve_model(sample_model) if r.kind == "wedge"][0]
    assert wedge.mesh.vertices.shape == (6, 3)
