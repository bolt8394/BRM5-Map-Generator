import json
import pathlib

import numpy as np
import pytest

from config import RotationConfig
from geometry import world_mesh
from model import Model, resolve_model
from rotation import (
    axis_rotation,
    euler_to_matrix,
    export_euler,
    matrix_to_euler,
    same_orientation,
    wrap_angle,
)

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])
Z = np.array([0, 0, 1.0])


# ---- individual axes (right-handed) -----------------------------------------
def test_rotation_about_x():
    m = euler_to_matrix(90, 0, 0)
    assert np.allclose(m @ Y, Z) and np.allclose(m @ Z, -Y) and np.allclose(m @ X, X)


def test_rotation_about_y():
    m = euler_to_matrix(0, 90, 0)
    assert np.allclose(m @ Z, X) and np.allclose(m @ X, -Z) and np.allclose(m @ Y, Y)


def test_rotation_about_z():
    m = euler_to_matrix(0, 0, 90)
    assert np.allclose(m @ X, Y) and np.allclose(m @ Y, -X) and np.allclose(m @ Z, Z)


# ---- combined rotations and order -------------------------------------------
def test_default_order_is_z_then_x_then_y_about_fixed_axes():
    rx, ry, rz = 30, 40, 50
    expected = axis_rotation("y", ry) @ axis_rotation("x", rx) @ axis_rotation("z", rz)
    assert np.allclose(euler_to_matrix(rx, ry, rz), expected)


def test_two_axis_combination():
    expected = axis_rotation("y", 60) @ axis_rotation("x", 20)
    assert np.allclose(euler_to_matrix(20, 60, 0), expected)


def test_rotations_do_not_commute():
    a = euler_to_matrix(90, 90, 0, RotationConfig(order="xyz"))
    b = euler_to_matrix(90, 90, 0, RotationConfig(order="yxz"))
    assert not np.allclose(a, b)


@pytest.mark.parametrize("order", ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"])
def test_extrinsic_order_matches_manual_product(order):
    cfg = RotationConfig(order=order, frame="extrinsic")
    angles = {"x": 25, "y": -70, "z": 110}
    expected = np.eye(3)
    for axis in order:  # first axis applied first -> rightmost factor
        expected = axis_rotation(axis, angles[axis]) @ expected
    assert np.allclose(euler_to_matrix(25, -70, 110, cfg), expected)


def test_intrinsic_frame_uses_moving_axes():
    cfg = RotationConfig(order="zxy", frame="intrinsic")
    expected = axis_rotation("z", 50) @ axis_rotation("x", 30) @ axis_rotation("y", 40)
    assert np.allclose(euler_to_matrix(30, 40, 50, cfg), expected)
    assert not np.allclose(euler_to_matrix(30, 40, 50, cfg), euler_to_matrix(30, 40, 50))


def test_axis_sign_flips_direction():
    flipped = RotationConfig(axis_signs=(-1, 1, 1))
    assert np.allclose(euler_to_matrix(30, 0, 0, flipped), euler_to_matrix(-30, 0, 0))


def test_all_three_axes_gives_valid_rotation():
    m = euler_to_matrix(33, -47, 121)
    assert np.allclose(m @ m.T, np.eye(3)) and np.linalg.det(m) == pytest.approx(1)


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        euler_to_matrix(0, 0, 0, RotationConfig(order="xxy"))
    with pytest.raises(ValueError):
        euler_to_matrix(0, 0, 0, RotationConfig(frame="sideways"))


# ---- wrapping and equivalence -----------------------------------------------
@pytest.mark.parametrize(
    "raw,wrapped",
    [(0, 0), (180, 180), (-180, 180), (181, -179), (-181, 179), (190, -170), (360, 0), (540, 180), (-540, 180), (719.5, -0.5)],
)
def test_wrap_angle(raw, wrapped):
    assert wrap_angle(raw) == pytest.approx(wrapped)


def test_wrap_never_returns_negative_zero():
    assert str(wrap_angle(-0.0)) == "0.0"


@pytest.mark.parametrize("angle", [179.999, -179.999, 180, -180])
def test_angles_near_plus_minus_180_describe_the_same_orientation(angle):
    for axis in "xyz":
        a = axis_rotation(axis, angle)
        b = axis_rotation(axis, wrap_angle(angle))
        assert same_orientation(a, b)
    assert same_orientation(axis_rotation("y", 180), axis_rotation("y", -180))


def test_different_euler_triples_can_be_the_same_orientation():
    # Rx(180) * Rz(180) == Ry(180)
    assert same_orientation(euler_to_matrix(180, 0, 180), euler_to_matrix(0, 180, 0))
    assert matrix_to_euler(euler_to_matrix(180, 0, 180)) == pytest.approx(matrix_to_euler(euler_to_matrix(0, 180, 0)), abs=1e-6)


def test_canonical_euler_round_trip_for_random_orientations():
    rng = np.random.default_rng(42)
    for _ in range(200):
        rx, rz = rng.uniform(-180, 180, 2)
        ry = rng.uniform(-179, 179)
        m = euler_to_matrix(rx, ry, rz)
        assert same_orientation(m, euler_to_matrix(*matrix_to_euler(m)), tol=1e-7)


def test_changing_one_axis_can_change_canonical_triple_but_not_intent():
    """The behaviour described in the spec: the exported triple may differ from what was typed,
    but both describe exactly the same orientation, and the typed intent is left untouched."""
    cfg = RotationConfig(normalize_export=True)
    typed = (170.0, 100.0, -160.0)  # middle angle outside +-90 -> canonical form is different
    out = export_euler(*typed, cfg)
    assert out != pytest.approx(typed)
    assert same_orientation(euler_to_matrix(*typed, cfg), euler_to_matrix(*out, cfg), tol=1e-7)


def test_export_keeps_typed_angles_by_default():
    assert export_euler(10, 380, -190) == pytest.approx((10, 20, 170))


# ---- pivot and preview/export agreement ---------------------------------------
@pytest.mark.parametrize("normalize", [False, True])
def test_preview_orientation_matches_exported_orientation(normalize):
    m = Model()
    m.config.rotation.normalize_export = normalize
    m.add("wedge", size=(4, 2, 6), position=(1, 2, 3), rotation=(35, 140, -75))
    m.add("cuboid", size=(1, 2, 3), position=(-4, 0, 9), rotation=(190, -20, 5))
    for r in resolve_model(m):
        from_export = euler_to_matrix(*r.rotation, m.config.rotation)
        assert same_orientation(from_export, r.matrix, tol=1e-7)
        rebuilt = world_mesh(r.kind, r.size, r.position, from_export, m.config.wedge.high_side)
        assert np.allclose(rebuilt.vertices, r.mesh.vertices, atol=1e-7)


def test_rotation_not_applied_twice_or_mutated_by_pipeline():
    m = Model()
    s = m.add("cuboid", rotation=(30, 40, 50))
    for _ in range(3):
        resolve_model(m)
    assert s.rotation == (30.0, 40.0, 50.0)


# ---- comparison with real console results (to be supplied) ----------------------
SAMPLES = pathlib.Path(__file__).with_name("console_samples.json")


def _samples():
    if not SAMPLES.exists():
        return []
    return json.loads(SAMPLES.read_text()).get("samples", [])


@pytest.mark.skipif(not _samples(), reason="no recorded console results yet; see README 'Calibrating rotation'")
@pytest.mark.parametrize("sample", _samples())
def test_matches_recorded_console_orientation(sample):
    """Each sample: {"euler": [rx, ry, rz], "x_axis": [..], "y_axis": [..], "z_axis": [..]} where the
    axes are where the object's local X/Y/Z end up in world space, measured in the real console."""
    m = euler_to_matrix(*sample["euler"])
    assert np.allclose(m @ X, sample["x_axis"], atol=1e-2)
    assert np.allclose(m @ Y, sample["y_axis"], atol=1e-2)
    assert np.allclose(m @ Z, sample["z_axis"], atol=1e-2)
