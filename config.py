"""Application and console configuration.

Everything that is a *guess* about the custom Studio console lives here, so it can
be changed without touching geometry or GUI code.  See UNVERIFIED_ASSUMPTIONS.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CUBOID = "cuboid"
WEDGE = "wedge"
CYLINDER = "cylinder"
SHAPE_KINDS = (CUBOID, WEDGE, CYLINDER)

_COMMON = {
    "size": "size {world_id} % {sx} {sy} {sz}",
    "color": "color {world_id} % {r} {g} {b}",
    "move": "move {world_id} % {x} {y} {z} {rx} {ry} {rz}",
}

DEFAULT_TEMPLATES = {
    CUBOID: {"create": "create {world_id} part {x} {y} {z}", **_COMMON},
    # Only the wedge *creation* syntax is documented.  size/color/move are reused
    # from the cuboid syntax as an UNVERIFIED assumption; edit them here if the
    # console uses different commands for wedges.
    WEDGE: {"create": "create {world_id} wedge {x} {y} {z}", **_COMMON},
    # 'create ... cylinder' is documented; size/color/move reuse the cuboid syntax (UNVERIFIED).
    CYLINDER: {"create": "create {world_id} cylinder {x} {y} {z}", **_COMMON},
}

UNVERIFIED_ASSUMPTIONS = [
    "Coordinate system is Y-up, right-handed (as specified; not tested in the console).",
    "Rotation convention: Euler angles in degrees, applied about FIXED world axes in the order "
    "Z, then X, then Y (matrix = Ry*Rx*Rz, Unity-like). Order, frame (fixed/moving axes) and per-axis "
    "sign are configurable in config.RotationConfig. Not verified against the console.",
    "Rotation pivot is the centre of each shape's bounding box.",
    "Wedge size/color/move commands reuse the cuboid syntax (only 'create ... wedge' is documented).",
    "Wedge slope orientation: the vertical face is on the +Z side and the slope descends toward -Z "
    "(config.WedgeConfig.high_side). The console's real wedge orientation is unknown.",
    "Cuboid and wedge 'position' is the bounding-box centre for create AND move commands.",
    "RGB values are exported as integers 0-255 (config.ConsoleConfig.color_format).",
    "The '%' selector in size/color/move refers to the most recently created object.",
    "Console input is cleared with Ctrl+A then Backspace (or by counting backspaces); "
    "the console's real behaviour is untested.",
    "Imported triangle faces: the right-angle corner, thin axis and slope direction of each wedge follow "
    "the 'Wedge vertical face on' setting, and the slab is centred on the face plane. Wedge orientations "
    "are stored as exact matrices and converted to Euler angles only at export, using the rotation "
    "convention above, so changing that convention re-exports the same pose.",
    "Cylinder: its round faces point along the local X axis when spawned (config.CylinderConfig.axis). "
    "Its size is exported as (length along the axis, diameter, diameter) - an assumption about how the "
    "console's 'size' maps onto a cylinder. If the console uses (diameter, length, diameter) or similar, "
    "the imported cylinders will be wrong.",
    "Box / cylinder recognition only converts COMPLETE, clean solids; flat rectangles that are not part of "
    "one become thin cuboid slabs (thickness setting) centred on the face plane.",
    "Console responses cannot be read, so execution is reported as 'submitted', never 'confirmed', "
    "unless you supply a verifier.",
]


@dataclass
class RotationConfig:
    order: str = "zxy"  # axes in order of application
    frame: str = "extrinsic"  # "extrinsic" = fixed world axes, "intrinsic" = moving local axes
    axis_signs: tuple = (1, 1, 1)  # multiply (rx, ry, rz) before use; -1 flips handedness of one axis
    normalize_export: bool = False  # export canonical Euler triple recomputed from the orientation

    def validate(self) -> None:
        if sorted(self.order.lower()) != ["x", "y", "z"]:
            raise ValueError("rotation order must be a permutation of 'xyz'")
        if self.frame not in ("extrinsic", "intrinsic"):
            raise ValueError("rotation frame must be 'extrinsic' or 'intrinsic'")
        if len(self.axis_signs) != 3 or any(s not in (1, -1) for s in self.axis_signs):
            raise ValueError("axis_signs must be three values of +1 or -1")


@dataclass
class ConsoleConfig:
    templates: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_TEMPLATES))
    color_format: str = "int255"  # or "float01"
    decimals: int = 3
    world_id_pattern: str = r"\S+"  # any non-empty string without whitespace


@dataclass
class WedgeConfig:
    high_side: str = "+z"  # which side holds the vertical face: +x -x +z -z


@dataclass
class CylinderConfig:
    axis: str = "x"  # local axis the round faces point along when a cylinder is spawned: x, y or z


@dataclass
class AutomationSettings:
    # Fast defaults mirror the user's Image-to-Model helper: clipboard -> clear input -> paste -> Enter.
    processing_wait: float = 0.0  # seconds to wait after Enter; inter-command delay handles pacing
    delay_between_commands: float = 0.05
    processing_timeout: float = 5.0  # max wait for a verifier to confirm
    focus_countdown: int = 3  # seconds the user gets to click the console input
    clear_method: str = "ctrl_a_delete"  # "none", "ctrl_a_delete", "backspace_count"
    clear_confirmed_safe: bool = True  # required before Ctrl+A / Delete is allowed
    paste_modifier: str = "ctrl"  # "ctrl" (spec) or "command"
    paste_delay: float = 0.02  # short pause after clearing and after paste, matching Image-to-Model
    key_hold: float = 0.02  # key hold for pyautogui / pydirectinput fallback
    modifier_hold: float = 0.02  # modifier settle time; also used by the keyboard package backend
    clip_settle: float = 0.02  # only used by verified paste
    verify_paste: bool = False  # False = fast direct paste; True = clipboard read-back and retries
    paste_retries: int = 0  # only used by verified paste
    input_backend: str = "keyboard"  # keyboard (same library as Image-to-Model), pyautogui or pydirectinput


@dataclass
class AppConfig:
    rotation: RotationConfig = field(default_factory=RotationConfig)
    console: ConsoleConfig = field(default_factory=ConsoleConfig)
    wedge: WedgeConfig = field(default_factory=WedgeConfig)
    cylinder: CylinderConfig = field(default_factory=CylinderConfig)
    automation: AutomationSettings = field(default_factory=AutomationSettings)
    anchor: str = "min_corner"

    def validate(self) -> None:
        self.rotation.validate()
        if self.wedge.high_side not in ("+x", "-x", "+z", "-z"):
            raise ValueError("wedge high_side must be one of +x -x +z -z")
        if self.cylinder.axis not in ("x", "y", "z"):
            raise ValueError("cylinder axis must be x, y or z")
        if self.console.color_format not in ("int255", "float01"):
            raise ValueError("color_format must be 'int255' or 'float01'")
        if self.anchor != "min_corner":
            raise ValueError("only the 'min_corner' anchor is implemented")
        if self.automation.clear_method not in ("none", "ctrl_a_delete", "backspace_count"):
            raise ValueError("unknown clear_method")
        if self.automation.input_backend not in ("keyboard", "pyautogui", "pydirectinput"):
            raise ValueError("input_backend must be 'keyboard', 'pyautogui' or 'pydirectinput'")

    # -- persistence ---------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        cfg = cls()
        rot = data.get("rotation", {})
        cfg.rotation = RotationConfig(
            order=rot.get("order", cfg.rotation.order),
            frame=rot.get("frame", cfg.rotation.frame),
            axis_signs=tuple(rot.get("axis_signs", cfg.rotation.axis_signs)),
            normalize_export=rot.get("normalize_export", cfg.rotation.normalize_export),
        )
        con = data.get("console", {})
        templates = copy.deepcopy(DEFAULT_TEMPLATES)
        for kind, tpl in con.get("templates", {}).items():
            templates.setdefault(kind, {}).update(tpl)
        cfg.console = ConsoleConfig(
            templates=templates,
            color_format=con.get("color_format", cfg.console.color_format),
            decimals=con.get("decimals", cfg.console.decimals),
            world_id_pattern=con.get("world_id_pattern", cfg.console.world_id_pattern),
        )
        cfg.wedge = WedgeConfig(**{**asdict(cfg.wedge), **data.get("wedge", {})})
        cfg.cylinder = CylinderConfig(**{**asdict(cfg.cylinder), **data.get("cylinder", {})})
        cfg.automation = AutomationSettings(**{**asdict(cfg.automation), **data.get("automation", {})})
        cfg.anchor = data.get("anchor", cfg.anchor)
        cfg.validate()
        return cfg

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "AppConfig":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
