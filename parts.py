"""A part the importers hand to the model: kind + bounding-box size/centre + exact orientation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import WEDGE


@dataclass(frozen=True)
class PartSpec:
    size: tuple  # bounding-box size (x, y, z), as sent to the console
    position: tuple  # bounding-box centre
    orientation: Optional[np.ndarray] = None  # exact 3x3 rotation (columns = local axes); None = unrotated
    kind: str = WEDGE
