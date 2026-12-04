"""Tests for the triangle -> wedge importer and for exact-orientation shapes."""
import json

import numpy as np
import pytest

from config import WEDGE, AppConfig, RotationConfig
from geometry import world_mesh
from model import Model, resolve_model
from rotation import euler_to_matrix
from triangle_wedges import (
    _WEDGE_FRAME,
    build_wedge,
    import_triangles,
    shift_to_origin,
    triangle_to_wedges,
)
from validation import ValidationError

HIGH_SIDES = ["+z", "-z", "+x", "-x"]
CONVENTIONS = [
    RotationConfig(),  # default: zxy, extrinsic
    RotationConfig(order="xyz", frame="intrinsic"),
    RotationConfig(order="yxz", axis_signs=(1, -1, 1)),
    RotationConfig(order="zyx", frame="intrinsic", axis_signs=(-1, 1, -1)),
]


# ------------------------------------------------------------------ helpers
def mid_triangle(spec, side):
    """Centre-plane triangle of a wedge (average of its two triangular faces), in world space."""
    v = world_mesh("wedge", spec.size, spec.position, spec.orientation, side).vertices
    return (v[0:3] + v[3:6]) / 2.0


def same_points(p, q, tol=1e-9):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return len(p) == len(q) and all(np.min(np.linalg.norm(q - row, axis=1)) < tol for row in p) and all(
        np.min(np.linalg.norm(p - row, axis=1)) < tol for row in q
    )


def area(tri):
    return 0.5 * float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))


def barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.array([1 - v - w, v, w])


def random_triangle(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-10, 10, size=(3, 3))


def cube_triangles(edge=1.0):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * edge
    idx = [  # 12 triangles, two per face
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]
    return np.array([[v[i] for i in tri] for tri in idx])


# ------------------------------------------------------------------ single wedge
@pytest.mark.parametrize("side", HIGH_SIDES)
@pytest.mark.parametrize("seed", range(5))
def test_build_wedge_reproduces_corner_and_legs(side, seed):
    rng = np.random.default_rng(seed)
    corner = rng.uniform(-5, 5, 3)
    leg_h = rng.uniform(-4, 4, 3)
    leg_up = rng.uniform(-4, 4, 3)
    leg_up -= leg_up @ leg_h / (leg_h @ leg_h) * leg_h  # make perpendicular
    w = build_wedge(corner, leg_h, leg_up, 0.3, side)
    assert np.isclose(np.linalg.det(w.orientation), 1.0)
    assert same_points(mid_triangle(w, side), [corner, corner + leg_h, corner + leg_up])
    v = world_mesh("wedge", w.size, w.position, w.orientation, side).vertices
    assert np.isclose(np.linalg.norm(v[0] - v[3]), 0.3)  # thickness between the two faces


def test_build_wedge_rejects_bad_input():
    with pytest.raises(ValidationError):
        build_wedge((0, 0, 0), (1, 0, 0), (1, 1, 0), 0.2)  # not perpendicular
    with pytest.raises(ValidationError):
        build_wedge((0, 0, 0), (0, 0, 0), (0, 1, 0), 0.2)  # zero leg
    with pytest.raises(ValidationError):
        build_wedge((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.2, "up")


# ------------------------------------------------------------------ triangle -> 2 wedges
@pytest.mark.parametrize("side", HIGH_SIDES)
@pytest.mark.parametrize("seed", range(8))
def test_two_wedges_tile_the_triangle(side, seed):
    tri = random_triangle(seed)
    wedges = triangle_to_wedges(*tri, thickness=0.25, high_side=side, single_for_right=False)
    assert len(wedges) == 2
    mids = [mid_triangle(w, side) for w in wedges]
    # both halves lie inside the triangle and together have its area
    for m in mids:
        for p in m:
            assert barycentric(p, *tri).min() > -1e-9
    assert np.isclose(sum(area(m) for m in mids), area(tri))
    # they share exactly the altitude edge
    shared = [p for p in mids[0] if np.min(np.linalg.norm(mids[1] - p, axis=1)) < 1e-9]
    assert len(shared) == 2
    # the thin axis is the face normal and its size is the thickness
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    normal /= np.linalg.norm(normal)
    thin = _WEDGE_FRAME[side][0]
    for w in wedges:
        assert np.isclose(abs(w.orientation[:, thin] @ normal), 1.0)
        assert np.isclose(w.size[thin], 0.25)


@pytest.mark.parametrize("side", HIGH_SIDES)
def test_right_triangle_uses_one_wedge(side):
    tri = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0]], float)
    one = triangle_to_wedges(*tri, thickness=0.2, high_side=side)
    two = triangle_to_wedges(*tri, thickness=0.2, high_side=side, single_for_right=False)
    assert len(one) == 1 and len(two) == 2
    assert np.isclose(area(mid_triangle(one[0], side)), 6.0)
    assert np.isclose(sum(area(mid_triangle(w, side)) for w in two), 6.0)


def test_degenerate_triangles_make_no_wedges():
    assert triangle_to_wedges((0, 0, 0), (1, 0, 0), (2, 0, 0), 0.2) == []  # collinear
    assert triangle_to_wedges((0, 0, 0), (1, 0, 0), (0.5, 1e-4, 0), 0.2, min_leg=1e-3) == []  # sliver
    assert triangle_to_wedges((0, 0, 0), (0, 0, 0), (0, 0, 0), 0.2) == []  # a point


# ------------------------------------------------------------------ model pipeline and conventions
@pytest.mark.parametrize("cfg", CONVENTIONS)
@pytest.mark.parametrize("side", HIGH_SIDES)
def test_exported_euler_reproduces_orientation(cfg, side):
    config = AppConfig()
    config.rotation, config.wedge.high_side = cfg, side
    raw = []
    for seed in range(3):
        raw.extend(triangle_to_wedges(*random_triangle(seed), 0.2, side, single_for_right=False))
    shifted = shift_to_origin(raw)
    offset = np.asarray(shifted[0].position) - np.asarray(raw[0].position)
    model = Model(config)
    model.add_many(WEDGE, [dict(size=w.size, position=w.position, orientation=w.orientation) for w in shifted])
    assert np.allclose(model.anchor(), 0.0, atol=1e-9)  # exported coordinates == stored coordinates
    for r, w in zip(resolve_model(model), raw):
        # Euler triple under the console convention gives back the intended matrix ...
        assert np.allclose(euler_to_matrix(*r.rotation, cfg), w.orientation, atol=1e-9)
        # ... also after the 3-decimal rounding used in the commands
        rounded = [round(v, 3) for v in r.rotation]
        assert np.allclose(euler_to_matrix(*rounded, cfg), w.orientation, atol=5e-5)
        # and the preview shows exactly the geometry that was built (moved by the shift)
        expected = world_mesh("wedge", w.size, w.position, w.orientation, side).vertices + offset
        assert np.allclose(r.mesh.vertices, expected, atol=1e-9)


@pytest.mark.parametrize("cfg", CONVENTIONS)
def test_gimbal_lock_orientation_survives_export(cfg):
    angles = {"x": 30.0, "y": 40.0, "z": 20.0}
    angles[cfg.order[1]] = 90.0  # middle axis at 90 degrees = gimbal lock
    target = euler_to_matrix(angles["x"], angles["y"], angles["z"], cfg)
    config = AppConfig()
    config.rotation = cfg
    model = Model(config)
    model.add(WEDGE, orientation=target)
    r = resolve_model(model)[0]
    assert np.allclose(euler_to_matrix(*r.rotation, cfg), target, atol=1e-9)


def test_changing_convention_keeps_the_pose():
    model = Model()
    tri = random_triangle(3)
    w = triangle_to_wedges(*tri, 0.2, "+z", single_for_right=False)[0]
    model.add(WEDGE, size=w.size, position=w.position, orientation=w.orientation)
    before = resolve_model(model)[0]
    model.config.rotation.order = "xyz"
    model.config.rotation.frame = "intrinsic"
    after = resolve_model(model)[0]
    assert np.allclose(before.mesh.vertices, after.mesh.vertices)  # same pose ...
    assert not np.allclose(before.rotation, after.rotation)  # ... different numbers for the console


def test_update_duplicate_and_save_keep_or_replace_orientation():
    model = Model()
    w = triangle_to_wedges(*random_triangle(5), 0.2, "+z", single_for_right=False)[0]
    shape = model.add(WEDGE, size=w.size, position=w.position, orientation=w.orientation)
    shown = model.effective_rotation(shape)

    # editing the position with the shown angles untouched keeps the exact orientation
    model.update(shape.uid, position=(1, 2, 3), rotation=[f"{v:.6f}" for v in shown])
    assert shape.orientation is not None and np.allclose(shape.orientation, w.orientation)

    # a copy keeps it, as its own array
    copy_ = model.duplicate(shape.uid)
    assert np.allclose(copy_.orientation, w.orientation) and copy_.orientation is not shape.orientation

    # save / load round trip
    clone = Model()
    clone.load_dict(json.loads(json.dumps(model.to_dict())))
    for a, b in zip(resolve_model(model), resolve_model(clone)):
        assert np.allclose(a.mesh.vertices, b.mesh.vertices)

    # typing different angles replaces it
    model.update(shape.uid, rotation=(0, 0, 0))
    assert shape.orientation is None
    assert np.allclose(resolve_model(model)[0].matrix, np.eye(3))


def test_invalid_orientation_is_rejected():
    model = Model()
    with pytest.raises(ValidationError):
        model.add(WEDGE, orientation=np.diag([1.0, 1.0, -1.0]))  # mirror, not a rotation
    with pytest.raises(ValidationError):
        model.add(WEDGE, orientation=np.eye(2))


# ------------------------------------------------------------------ whole-mesh import
@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("side", HIGH_SIDES)
def test_cube_import_covers_the_surface(single, side):
    result = import_triangles(
        triangles=cube_triangles(), target_size=10.0, up_axis="y", thickness=0.2, high_side=side,
        max_parts=100, single_wedge_for_right_triangles=single,
    )
    assert len(result.parts) == (12 if single else 24)
    assert result.skipped == 0
    assert np.isclose(sum(area(mid_triangle(w, side)) for w in result.parts), 6 * 10.0 ** 2)
    model = Model()
    model.config.wedge.high_side = side
    model.add_many(WEDGE, [dict(size=w.size, position=w.position, orientation=w.orientation) for w in result.parts])
    assert np.allclose(model.anchor(), 0.0, atol=1e-9)


def test_z_up_meshes_are_converted_to_y_up():
    flat = np.array([[[0, 0, 0], [10, 0, 0], [0, 6, 0]]], float)  # lies in the XY plane, Z-up file
    result = import_triangles(triangles=flat, target_size=10.0, up_axis="z", thickness=0.2, max_parts=10)
    side = "+z"
    (w,) = result.parts
    mid = mid_triangle(w, side)
    assert np.ptp(mid[:, 1]) < 1e-9  # flat in the file's XY plane -> horizontal (constant world Y)
    assert np.isclose(np.ptp(mid[:, 0]), 10.0) and np.isclose(np.ptp(mid[:, 2]), 6.0)
    assert np.isclose(area(mid), 30.0)


def test_part_cap_and_bad_arguments():
    with pytest.raises(ValidationError, match="more than 5 wedges"):
        import_triangles(triangles=cube_triangles(), up_axis="y", max_parts=5)
    with pytest.raises(ValidationError):
        import_triangles(triangles=cube_triangles(), up_axis="y", thickness=0.0)
    with pytest.raises(ValidationError):
        import_triangles(triangles=np.zeros((2, 3, 3)), up_axis="y")  # no size
    degenerate = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [5, 0, 0], [9, 0, 0]]], float)
    with pytest.raises(ValidationError, match="degenerate"):
        import_triangles(triangles=degenerate, up_axis="y")
