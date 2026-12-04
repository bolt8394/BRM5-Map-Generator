import re

import pytest

from command_generator import commands_to_text, fmt_number, generate_commands
from config import AppConfig
from model import Model
from validation import ValidationError


def test_cuboid_command_sequence_and_syntax():
    m = Model()
    m.world_id = "7"
    m.add("cuboid", size=(6, 2, 6), position=(0, 1, 0), rotation=(0, 45, 0), color=(120, 121, 122))
    m.set_start_from_current_anchor()  # exported coordinates == typed coordinates
    assert generate_commands(m) == [
        "create 7 part 0.000 1.000 0.000",
        "size 7 % 6.000 2.000 6.000",
        "color 7 % 120 121 122",
        "move 7 % 0.000 1.000 0.000 0.000 45.000 0.000",
    ]


def test_wedge_uses_the_wedge_creation_keyword():
    m = Model()
    m.world_id = "9"
    m.add("wedge", size=(4, 2, 6), position=(10, 5, 20))
    m.set_start_from_current_anchor()
    cmds = generate_commands(m)
    assert cmds[0] == "create 9 wedge 10.000 5.000 20.000"
    assert cmds[1:] == ["size 9 % 4.000 2.000 6.000", "color 9 % 163 162 165", "move 9 % 10.000 5.000 20.000 0.000 0.000 0.000"]


def test_each_shape_gets_the_right_keyword_in_order(sample_model):
    creates = [c.split()[2] for c in generate_commands(sample_model) if c.startswith("create")]
    assert creates == ["part", "wedge", "part"]


def test_world_id_is_in_every_command(sample_model):
    sample_model.world_id = "my-world_3"
    for c in generate_commands(sample_model):
        assert c.split()[1] == "my-world_3"


def test_order_is_create_size_color_move_per_object(sample_model):
    verbs = [c.split()[0] for c in generate_commands(sample_model)]
    assert verbs == ["create", "size", "color", "move"] * 3


def test_command_count_is_four_per_shape_by_default(sample_model):
    assert len(generate_commands(sample_model)) == 4 * sample_model.count()


def test_three_decimal_formatting_without_scientific_notation():
    m = Model()
    m.add("cuboid", size=(1e-7 + 2, 3.14159265, 1e6), position=(1 / 3, -2 / 3, 1e9))
    m.set_start_from_current_anchor()
    text = "\n".join(generate_commands(m))
    assert not re.search(r"\d[eE][+-]?\d", text)  # no scientific notation
    assert "0.333" in text and "-0.667" in text and "3.142" in text and "1000000000.000" in text
    for token in re.findall(r"-?\d+\.\d+", text):
        assert len(token.split(".")[1]) == 3


@pytest.mark.parametrize("value,expected", [(-0.0001, "0.000"), (-0.0, "0.000"), (0.0005, "0.001"), (12, "12.000")])
def test_no_negative_zero(value, expected):
    assert fmt_number(value) == expected


def test_non_finite_numbers_are_refused():
    with pytest.raises(ValidationError):
        fmt_number(float("nan"))
    with pytest.raises(ValidationError):
        fmt_number(float("inf"))


def test_no_leading_trailing_whitespace_or_blank_lines(sample_model):
    sample_model.world_id = "  12  "  # whitespace around the id is stripped
    cmds = generate_commands(sample_model)
    for c in cmds:
        assert c == c.strip() and c != "" and "\n" not in c and "\t" not in c and "  " not in c
    text = commands_to_text(cmds)
    assert "\n\n" not in text and not text.startswith((" ", "\n")) and not text.endswith(("\n", " "))
    assert text.split("\n") == cmds


def test_scaled_positions_and_sizes_in_commands():
    m = Model()
    m.world_id = "1"
    m.add("cuboid", size=(2, 2, 2), position=(0, 0, 0))
    m.add("cuboid", size=(2, 2, 2), position=(10, 0, 0))
    m.start = (100, 0, 0)
    m.scale = 2
    cmds = generate_commands(m)
    assert cmds[1] == "size 1 % 4.000 4.000 4.000"
    assert cmds[0] == "create 1 part 102.000 2.000 2.000"  # anchor (-1,-1,-1) -> offset (1,1,1)*2 from start
    assert cmds[4] == "create 1 part 122.000 2.000 2.000"


def test_output_is_deterministic(sample_model):
    assert generate_commands(sample_model) == generate_commands(sample_model)
    other = Model()
    other.load_dict(sample_model.to_dict())
    assert generate_commands(other) == generate_commands(sample_model)


def test_float_colour_format_option():
    m = Model()
    m.config.console.color_format = "float01"
    m.add("cuboid", color=(255, 0, 51))
    assert generate_commands(m)[2] == "color 1 % 1.000 0.000 0.200"


def test_wedge_templates_can_be_overridden_without_code_changes():
    cfg = AppConfig()
    cfg.console.templates["wedge"]["size"] = "wsize {world_id} % {sx} {sy} {sz}"
    m = Model(cfg)
    m.add("wedge")
    assert generate_commands(m)[1].startswith("wsize 1 %")


def test_empty_model_generates_no_commands(model):
    assert generate_commands(model) == []


def test_bad_template_is_caught_by_validation():
    cfg = AppConfig()
    cfg.console.templates["cuboid"]["create"] = "  create {world_id} part {x} {y} {z}\n"
    m = Model(cfg)
    m.add("cuboid")
    cmds = generate_commands(m)
    assert cmds[0] == "create 1 part 2.000 2.000 2.000"  # stray whitespace in the template is stripped
    assert all(c == c.strip() for c in cmds)
