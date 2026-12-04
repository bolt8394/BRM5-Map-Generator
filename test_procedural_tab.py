"""Headless regression tests for the procedural building button handler."""
from model import Model
from procedural_tab import ProceduralTab


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _App:
    def __init__(self):
        self.model = Model()
        self.selected_uid = None
        self.status = ""

    def set_status(self, text):
        self.status = text


def _handler_with_default_fields():
    """Build the handler without Tk so this can run in headless CI."""
    tab = ProceduralTab.__new__(ProceduralTab)
    tab.app = _App()
    tab.previous = {"road": [], "building": []}
    values = {
        "build_origin": "0, 0, 0",
        # These two labels were used by the previous GUI defaults. The handler
        # must continue to accept them as aliases for compatibility.
        "build_style": "Generic",
        "build_footprint": "Rectangular",
        "build_width": "40",
        "build_depth": "36",
        "build_floors": "2",
        "build_floor_height": "12",
        "build_wall": "1",
        "build_floor": "1",
        "build_ceiling": "1",
        "build_roof": "1",
        "build_door_width": "5",
        "build_door_height": "8",
        "build_room_door": "5",
        "build_corridor": "15",
        "build_stair_width": "4.2",
        "build_stair_depth": "1.6",
        "build_stair_riser": "0.8",
        "build_stair_type": "Random",
        "build_room_layout": "Hybrid",
        "build_room_seed": "1",
        "build_room_distribution": "Institutional",
        "build_room_shape": "Random",
        "build_room_weights": (
            "small=1,standard=3,large=1,office=2,classroom=2,storage=1,"
            "kitchen=1,bathroom=1,hall=1,lobby=1"
        ),
        "build_density_min": "0.35",
        "build_density_max": "0.75",
        "build_window_mode": "Consistent",
        "build_window_min_w": "3",
        "build_window_max_w": "6",
        "build_window_min_h": "2.5",
        "build_window_max_h": "4",
        "build_roof_style": "Flat",
        "build_wall_colour": "178, 178, 172",
        "build_roof_colour": "88, 90, 92",
        "build_window_colour": "105, 170, 210",
    }
    for name, value in values.items():
        setattr(tab, name, _Value(value))
    tab.build_replace = _Value(True)
    return tab


def test_generate_building_button_handler_generates_from_previous_default_labels():
    tab = _handler_with_default_fields()
    tab.generate_building()

    assert tab.app.status.startswith("Generated building:")
    assert len(tab.app.model.shapes) > 0
    assert tab.previous["building"]
