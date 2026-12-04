import numpy as np
import pytest

from model import Model, resolve_model
from validation import ValidationError


def positions(m, **kw):
    return np.array([r.position for r in resolve_model(m, **kw)])


def test_changing_start_translates_every_shape_by_the_same_delta(sample_model):
    sample_model.start = (0, 0, 0)
    origin = resolve_model(sample_model)
    sample_model.start = (10, -5, 7)
    shifted = resolve_model(sample_model)
    for a, b in zip(origin, shifted):
        assert np.allclose(np.array(b.position) - np.array(a.position), [10, -5, 7])
        assert b.size == a.size and b.rotation == a.rotation and b.color == a.color
        assert np.allclose(b.mesh.vertices - a.mesh.vertices, [10, -5, 7])


def test_anchor_is_the_minimum_corner_of_unrotated_bounds(sample_model):
    sample_model.start = (3, 4, 5)
    sample_model.scale = 2.5
    lows = [np.array(r.position) - np.array(r.size) / 2 for r in resolve_model(sample_model)]
    assert np.allclose(np.min(lows, axis=0), [3, 4, 5])


def test_scaling_preserves_relative_positions(sample_model):
    sample_model.start = (1, 2, 3)
    base = positions(sample_model, scale=1.0)
    for k in (0.5, 2.0, 3.7):
        scaled = positions(sample_model, scale=k)
        assert np.allclose(scaled - np.array([1, 2, 3]), (base - np.array([1, 2, 3])) * k)


def test_scaling_multiplies_sizes_but_not_rotation_colour_or_world_id(sample_model):
    before = resolve_model(sample_model)
    sample_model.scale = 3
    after = resolve_model(sample_model)
    for a, b in zip(before, after):
        assert np.allclose(np.array(b.size), np.array(a.size) * 3)
        assert a.rotation == b.rotation and a.color == b.color
    assert sample_model.world_id == "7"


def test_proportional_resize_preserves_size_ratios(sample_model):
    a = np.array(resolve_model(sample_model)[0].size)
    sample_model.scale = 4.2
    b = np.array(resolve_model(sample_model)[0].size)
    assert np.allclose(a / a[0], b / b[0])


def test_repeated_changes_do_not_accumulate_error(sample_model):
    original = [(r.size, r.position) for r in resolve_model(sample_model)]
    for k in (1.1, 0.37, 9.9, 0.001, 123.456):
        sample_model.scale = k
        sample_model.start = (k, -k, k / 3)
    sample_model.scale = 1
    sample_model.start = (0, 0, 0)
    for (size, pos), r in zip(original, resolve_model(sample_model)):
        assert r.size == size and r.position == pos  # bit-for-bit, not just close


def test_original_model_data_is_never_modified(sample_model):
    before = sample_model.to_dict()["shapes"]
    sample_model.scale = 5
    sample_model.start = (9, 9, 9)
    resolve_model(sample_model)
    assert sample_model.to_dict()["shapes"] == before


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), "x", ""])
def test_invalid_scale_is_rejected_and_state_kept(model, bad):
    model.scale = 2
    with pytest.raises(ValidationError):
        model.scale = bad
    assert model.scale == 2


def test_invalid_start_is_rejected(model):
    with pytest.raises(ValidationError):
        model.start = (1, float("nan"), 2)
    with pytest.raises(ValidationError):
        model.start = (1, 2)


def test_world_id_not_scaled_and_validated(model):
    model.world_id = " abc "
    assert model.world_id == "abc"
    with pytest.raises(ValidationError):
        model.world_id = "   "
    with pytest.raises(ValidationError):
        model.world_id = "two words"


def test_set_start_from_current_anchor(sample_model):
    sample_model.set_start_from_current_anchor()
    assert np.allclose(sample_model.start, sample_model.anchor())
    # with start == original anchor nothing moves
    for s, r in zip(sample_model.shapes, resolve_model(sample_model)):
        assert np.allclose(r.position, s.position)
