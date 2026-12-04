"""Input and command validation. No dependencies on other project modules."""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence


class ValidationError(ValueError):
    """Raised for any invalid user input or generated command."""


def parse_float(value, name: str = "value") -> float:
    """Parse a number from text or a number; reject empty, NaN and infinite values."""
    if isinstance(value, bool):
        raise ValidationError(f"{name}: not a number")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValidationError(f"{name}: empty")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{name}: '{value}' is not a number") from None
    if not math.isfinite(number):
        raise ValidationError(f"{name}: must be finite")
    return number


def parse_vec3(values: Sequence, name: str = "vector") -> tuple:
    if len(values) != 3:
        raise ValidationError(f"{name}: expected 3 values")
    return tuple(parse_float(v, f"{name}[{i}]") for i, v in enumerate(values))


def validate_size(values: Sequence, name: str = "size") -> tuple:
    vec = parse_vec3(values, name)
    if any(v <= 0 for v in vec):
        raise ValidationError(f"{name}: every dimension must be greater than zero")
    return vec


def validate_color(values: Sequence, name: str = "color") -> tuple:
    if len(values) != 3:
        raise ValidationError(f"{name}: expected 3 values")
    out = []
    for i, v in enumerate(values):
        f = parse_float(v, f"{name}[{i}]")
        if f != int(f):
            raise ValidationError(f"{name}[{i}]: must be a whole number")
        if not 0 <= int(f) <= 255:
            raise ValidationError(f"{name}[{i}]: must be between 0 and 255")
        out.append(int(f))
    return tuple(out)


def validate_scale(value, name: str = "scale") -> float:
    f = parse_float(value, name)
    if f <= 0:
        raise ValidationError(f"{name}: must be greater than zero")
    return f


def validate_world_id(world_id, pattern: str = r"\S+") -> str:
    if not isinstance(world_id, str):
        world_id = str(world_id)
    world_id = world_id.strip()
    if not world_id:
        raise ValidationError("world_id: must not be empty")
    if not re.fullmatch(pattern, world_id):
        raise ValidationError(f"world_id: '{world_id}' does not match the console's rules")
    return world_id


_BAD_TOKENS = {"nan", "inf", "+inf", "-inf", "infinity", "-infinity", "+infinity"}


def validate_command(command) -> str:
    """Return the command unchanged if it is a clean single-line string, else raise."""
    if not isinstance(command, str):
        raise ValidationError("command is not a string")
    if "\n" in command or "\r" in command:
        raise ValidationError("command contains a newline")
    if command != command.strip():
        raise ValidationError(f"command has leading/trailing whitespace: {command!r}")
    if not command:
        raise ValidationError("empty command")
    for token in command.split():
        if token.lower() in _BAD_TOKENS:
            raise ValidationError(f"non-finite number in command: {command!r}")
    return command


def validate_commands(commands: Iterable) -> list:
    out = []
    for i, c in enumerate(commands):
        try:
            out.append(validate_command(c))
        except ValidationError as exc:
            raise ValidationError(f"command {i + 1}: {exc}") from None
    return out
