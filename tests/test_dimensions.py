import math
import re

import numpy as np
import pytest

from command_generator import generate_commands
from dimension_calculator import compute_dimensions, scale_for_target
from model import Model, resolve_model
from validation import ValidationError


def test_empty_model_has_zero_dimensions_and_counts():
    d = compute_dimensions(Model())
    assert d.size == (0, 0, 0) and d.total == 0 and d.cuboids == 0 and d.wedges == 0


def test_unrotated_cuboid_dimensions():
    m = Model()
    m.add("cuboid", size=(2, 3, 4), position=(1, 2, 3))
    d = compute_dimensions(m)
    assert d.size == pytest.approx((2, 3, 4))
    assert d.minimum == pytest.approx((0, 0, 0))  # start (0,0,0) = anchor of that shape
    assert d.maximum == pytest.approx((2, 3, 4))


def test_rotation_enlarges_the_axis_aligned_bounds():
    m = Model()
    m.add("cuboid", size=(2, 2, 2), rotation=(0, 45, 0))
    d = compute_dimensions(m)
    assert d.size[0] == pytest.approx(2 * math.sqrt(2)) and d.size[2] == pytest.approx(2 * math.sqrt(2))
    assert d.size[1] == pytest.approx(2)


def test_overall_size_is_not_the_sum_of_individual_sizes():
    m = Model()
    m.add("cuboid", size=(4, 4, 4), position=(0, 0, 0))
    m.add("cuboid", size=(4, 4, 4), position=(2, 0, 0))  # overlapping
    assert compute_dimensions(m).size[0] == pytest.approx(6)  # not 8


def test_quarter_turned_wedge_swaps_width_and_depth():
    m = Model()
    m.add("wedge", size=(4, 2, 6), rotation=(0, 90, 0))
    assert compute_dimensions(m).size == pytest.approx((6, 2, 4))


def test_dimensions_update_after_every_kind_of_change():
    m = Model()
    s = m.add("cuboid", size=(2, 2, 2))
    assert compute_dimensions(m).size == pytest.approx((2, 2, 2))
    m.update(s.uid, size=(5, 2, 2))
    assert compute_dimensions(m).size[0] == pytest.approx(5)
    other = m.add("wedge", size=(1, 1, 1), position=(10, 0, 0))
    assert compute_dimensions(m).size[0] > 5
    m.update(other.uid, rotation=(0, 0, 45))
    assert compute_dimensions(m).total == 2
    m.remove(other.uid)
    d = compute_dimensions(m)
    assert d.size[0] == pytest.approx(5) and (d.cuboids, d.wedges, d.total) == (1, 0, 1)


def test_dimensions_match_transformed_vertices(sample_model):
    verts = np.vstack([r.mesh.vertices for r in resolve_model(sample_model)])
    d = compute_dimensions(sample_model)
    assert np.allclose(d.minimum, verts.min(axis=0)) and np.allclose(d.maximum, verts.max(axis=0))
    assert np.allclose(d.size, verts.max(axis=0) - verts.min(axis=0))


def test_dimensions_agree_with_exported_commands():
    m = Model()
    m.add("cuboid", size=(6, 2, 6), position=(0, 1, 0))
    m.add("wedge", size=(4, 3, 6), position=(5, 3.5, 2))
    m.start = (10, 20, 30)
    m.scale = 1.5
    sizes, moves = [], []
    for c in generate_commands(m):
        nums = [float(v) for v in re.findall(r"-?\d+\.\d+", c)]
        if c.startswith("size"):
            sizes.append(nums)
        elif c.startswith("move"):
            moves.append(nums)
    lo = np.min([np.array(p[:3]) - np.array(s) / 2 for p, s in zip(moves, sizes)], axis=0)
    hi = np.max([np.array(p[:3]) + np.array(s) / 2 for p, s in zip(moves, sizes)], axis=0)
    d = compute_dimensions(m)
    assert np.allclose(lo, d.minimum, atol=1e-3) and np.allclose(hi, d.maximum, atol=1e-3)


def test_model_data_is_not_modified_by_calculation(sample_model):
    before = sample_model.to_dict()
    compute_dimensions(sample_model)
    assert sample_model.to_dict() == before


@pytest.mark.parametrize("axis,index", [("x", 0), ("y", 1), ("z", 2)])
def test_scale_for_target_hits_the_target(sample_model, axis, index):
    k = scale_for_target(sample_model, axis, 25)
    sample_model.scale = k
    assert compute_dimensions(sample_model).size[index] == pytest.approx(25)


def test_target_scaling_is_proportional(sample_model):
    base = np.array(compute_dimensions(sample_model).size)
    sample_model.scale = scale_for_target(sample_model, "y", base[1] * 3)
    assert np.allclose(compute_dimensions(sample_model).size, base * 3)


@pytest.mark.parametrize("bad", [0, -4, "abc", "nan", "inf", ""])
def test_target_rejects_invalid_values(sample_model, bad):
    with pytest.raises(ValidationError):
        scale_for_target(sample_model, "x", bad)


def test_target_on_empty_model_and_bad_axis():
    with pytest.raises(ValidationError):
        scale_for_target(Model(), "x", 5)
    m = Model()
    m.add("cuboid")
    with pytest.raises(ValidationError):
        scale_for_target(m, "w", 5)
