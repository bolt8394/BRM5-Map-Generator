import pytest

from model import Model, Shape
from validation import (
    ValidationError,
    parse_float,
    validate_color,
    validate_command,
    validate_commands,
    validate_size,
    validate_world_id,
)


@pytest.mark.parametrize("bad", ["", "  ", "abc", "nan", "NaN", "inf", "-inf", None, True, float("nan"), float("inf")])
def test_parse_float_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        parse_float(bad)


@pytest.mark.parametrize("good,value", [("1.5", 1.5), (" -2 ", -2.0), (3, 3.0), ("1e3", 1000.0)])
def test_parse_float_accepts_numbers(good, value):
    assert parse_float(good) == value


@pytest.mark.parametrize("bad", [(0, 1, 1), (1, -1, 1), (1, 1), ("a", 1, 1), (1, float("inf"), 1)])
def test_size_validation(bad):
    with pytest.raises(ValidationError):
        validate_size(bad)


@pytest.mark.parametrize("bad", [(256, 0, 0), (-1, 0, 0), (1.5, 0, 0), (0, 0), ("x", 0, 0)])
def test_colour_validation(bad):
    with pytest.raises(ValidationError):
        validate_color(bad)


def test_colour_accepts_text_integers():
    assert validate_color(("255", "0", " 7 ")) == (255, 0, 7)


@pytest.mark.parametrize("bad", ["", "a b", "  "])
def test_world_id_rejects_empty_and_spaces(bad):
    with pytest.raises(ValidationError):
        validate_world_id(bad)


def test_world_id_is_kept_as_a_string():
    assert validate_world_id("007") == "007"


@pytest.mark.parametrize(
    "bad", ["", " x", "x ", "a\nb", "move 1 nan 2", "create 1 part inf 0 0", "\tx", 5]
)
def test_command_validation_rejects(bad):
    with pytest.raises(ValidationError):
        validate_command(bad)


def test_validate_commands_names_the_index():
    with pytest.raises(ValidationError, match="command 2"):
        validate_commands(["ok 1", " bad"])


def test_shape_creation_rejects_bad_data():
    with pytest.raises(ValidationError):
        Shape("cuboid", size=(0, 1, 1))
    with pytest.raises(ValidationError):
        Shape("sphere")
    with pytest.raises(ValidationError):
        Shape("cuboid", position=(float("nan"), 0, 0))


def test_failed_update_changes_nothing():
    m = Model()
    s = m.add("cuboid", size=(1, 2, 3), position=(4, 5, 6))
    with pytest.raises(ValidationError):
        m.update(s.uid, size=(9, 9, 9), position=("bad", 0, 0))
    assert s.size == (1, 2, 3) and s.position == (4, 5, 6)


def test_duplicate_and_delete():
    m = Model()
    a = m.add("wedge", size=(1, 2, 3), position=(4, 5, 6), color=(1, 2, 3))
    b = m.duplicate(a.uid)
    assert b.uid != a.uid and b.kind == "wedge" and b.size == a.size and b.position == (5, 5, 6)
    assert m.count() == 2 and m.count("wedge") == 2 and m.count("cuboid") == 0
    m.remove(a.uid)
    assert m.count() == 1


def test_model_listeners_fire_on_changes():
    m = Model()
    calls = []
    m.subscribe(lambda: calls.append(1))
    s = m.add("cuboid")
    m.update(s.uid, size=(2, 2, 2))
    m.scale = 2
    m.remove(s.uid)
    assert len(calls) == 4


def test_save_and_load_round_trip(sample_model):
    other = Model()
    other.load_dict(sample_model.to_dict())
    assert other.to_dict() == sample_model.to_dict()
