import pathlib
import sys

import matplotlib
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
matplotlib.use("Agg")

from model import Model  # noqa: E402


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def sample_model():
    m = Model()
    m.world_id = "7"
    m.add("cuboid", size=(6, 2, 6), position=(0, 1, 0), color=(120, 120, 120))
    m.add("wedge", size=(4, 3, 6), position=(1, 3.5, 0), rotation=(0, 90, 0), color=(200, 60, 60))
    m.add("cuboid", size=(2, 6, 2), position=(5, 3, -4), rotation=(10, 45, 20), color=(60, 60, 200))
    return m
