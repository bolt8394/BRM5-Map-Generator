"""Deterministic console command generation."""
from __future__ import annotations

import math
from typing import List

from model import Model, ResolvedShape, resolve_model
from validation import ValidationError, validate_commands, validate_world_id


def fmt_number(value: float, decimals: int = 3) -> str:
    if not math.isfinite(value):
        raise ValidationError(f"non-finite number: {value}")
    text = f"{value:.{decimals}f}"
    if text.lstrip("-").strip("0.") == "":  # avoid "-0.000"
        text = f"{0:.{decimals}f}"
    return text


def _fmt_color(color, mode: str) -> tuple:
    if mode == "float01":
        return tuple(fmt_number(c / 255.0, 3) for c in color)
    return tuple(str(int(c)) for c in color)


def commands_for_shape(shape: ResolvedShape, world_id: str, model: Model) -> List[str]:
    cfg = model.config.console
    d = cfg.decimals
    tpl = cfg.templates[shape.kind]
    x, y, z = (fmt_number(v, d) for v in shape.position)
    sx, sy, sz = (fmt_number(v, d) for v in shape.size)
    rx, ry, rz = (fmt_number(v, d) for v in shape.rotation)
    r, g, b = _fmt_color(shape.color, cfg.color_format)
    fields = dict(world_id=world_id, x=x, y=y, z=z, sx=sx, sy=sy, sz=sz, rx=rx, ry=ry, rz=rz, r=r, g=g, b=b)
    # Order: create, size, color, final position+rotation.
    return [tpl[key].format(**fields).strip() for key in ("create", "size", "color", "move")]


def generate_commands(model: Model) -> List[str]:
    world_id = validate_world_id(model.world_id, model.config.console.world_id_pattern)
    commands: List[str] = []
    for shape in resolve_model(model):
        commands.extend(commands_for_shape(shape, world_id, model))
    commands = [c.strip() for c in commands]
    return validate_commands(commands)


def commands_to_text(commands: List[str]) -> str:
    return "\n".join(validate_commands(commands))
