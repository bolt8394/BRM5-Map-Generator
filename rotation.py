"""Rotation mathematics.

Orientation is stored internally as a 3x3 rotation matrix built from the user's
intended Euler triple (rx, ry, rz) in degrees using the configurable convention in
config.RotationConfig.  Euler angles are only produced again at export time.

Default convention (UNVERIFIED against the console): fixed world axes, applied in
the order Z, X, Y, i.e. R = Ry @ Rx @ Rz.  All rotations are about the shape's
bounding-box centre.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from config import RotationConfig
from validation import ValidationError

_DEFAULT = RotationConfig()


def validate_orientation(matrix, tol: float = 1e-4) -> np.ndarray:
    """Return ``matrix`` as a clean 3x3 proper rotation, or raise ValidationError."""
    try:
        m = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        raise ValidationError("orientation: not a numeric 3x3 matrix") from None
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        raise ValidationError("orientation: must be a finite 3x3 matrix")
    if np.abs(m @ m.T - np.eye(3)).max() > tol or np.linalg.det(m) <= 0:
        raise ValidationError("orientation: must be a proper rotation matrix")
    u, _, vt = np.linalg.svd(m)
    return u @ vt  # snap to the nearest exact rotation


def wrap_angle(angle: float) -> float:
    """Wrap to (-180, 180]. +180 and -180 are the same orientation; 180 is used."""
    a = math.fmod(float(angle), 360.0)
    if a > 180.0:
        a -= 360.0
    elif a <= -180.0:
        a += 360.0
    return a + 0.0  # turns -0.0 into 0.0


def _sequence(cfg: RotationConfig) -> str:
    cfg.validate()
    return cfg.order.lower() if cfg.frame == "extrinsic" else cfg.order.upper()


def euler_to_matrix(rx: float, ry: float, rz: float, cfg: RotationConfig = _DEFAULT) -> np.ndarray:
    """Orientation matrix for the Euler triple (degrees) under convention ``cfg``."""
    angles = {
        "x": rx * cfg.axis_signs[0],
        "y": ry * cfg.axis_signs[1],
        "z": rz * cfg.axis_signs[2],
    }
    seq = _sequence(cfg)
    values = [angles[a] for a in cfg.order.lower()]
    return Rotation.from_euler(seq, values, degrees=True).as_matrix()


def matrix_to_euler(matrix, cfg: RotationConfig = _DEFAULT) -> tuple:
    """Canonical Euler triple (rx, ry, rz) in degrees for an orientation matrix.

    The middle angle of the sequence is limited to [-90, 90], so this triple can
    differ completely from what the user typed while describing the same pose.
    """
    seq = _sequence(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gimbal-lock warning: result is still valid
        angles = Rotation.from_matrix(np.asarray(matrix, dtype=float)).as_euler(seq, degrees=True)
    by_axis = dict(zip(cfg.order.lower(), angles))
    out = tuple(
        wrap_angle(by_axis[axis] * sign) for axis, sign in zip("xyz", cfg.axis_signs)
    )
    return out


def wrapped_euler(rx: float, ry: float, rz: float) -> tuple:
    return (wrap_angle(rx), wrap_angle(ry), wrap_angle(rz))


def export_euler(rx: float, ry: float, rz: float, cfg: RotationConfig = _DEFAULT) -> tuple:
    """Euler triple written to the console command."""
    if cfg.normalize_export:
        return matrix_to_euler(euler_to_matrix(rx, ry, rz, cfg), cfg)
    return wrapped_euler(rx, ry, rz)


def same_orientation(m1, m2, tol: float = 1e-9) -> bool:
    return bool(np.allclose(np.asarray(m1), np.asarray(m2), atol=tol))


def axis_rotation(axis: str, degrees: float) -> np.ndarray:
    """Plain right-handed rotation about one world axis (no config involved)."""
    return Rotation.from_euler(axis.lower(), degrees, degrees=True).as_matrix()
