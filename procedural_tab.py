"""Tkinter UI for the procedural road and building generators."""
from __future__ import annotations

from typing import Dict, List, Optional

from procedural_generators import (
    BuildingParams,
    RoadParams,
    generate_building_specs,
    generate_road_specs,
    parse_waypoints,
)
from validation import ValidationError, parse_float

try:
    import tkinter as tk
    from tkinter import ttk
except Exception:  # pragma: no cover - pure generators remain usable without a display
    tk = ttk = None  # type: ignore


def _find_notebook(widget) -> Optional[object]:
    if ttk is None:
        return None
    for child in widget.winfo_children():
        if isinstance(child, ttk.Notebook):
            return child
        found = _find_notebook(child)
        if found is not None:
            return found
    return None


def _numbers(text: str, count: int, label: str) -> tuple:
    import re
    from validation import parse_float
    values = [v for v in re.split(r"[,;\s]+", str(text).strip()) if v]
    if len(values) != count:
        raise ValidationError(f"{label}: expected {count} numbers")
    return tuple(parse_float(v, label) for v in values)


def _add_specs(app, specs: List[dict], previous: List[int], replace_previous: bool) -> List[int]:
    if not specs:
        raise ValidationError("generator produced no parts")
    model = app.model
    old = list(model.shapes)
    if replace_previous:
        drop = set(previous)
        model.shapes = [shape for shape in old if shape.uid not in drop]
    try:
        new_shapes = model.add_many(None, specs)
    except Exception:
        model.shapes = old
        raise
    app.selected_uid = None
    return [shape.uid for shape in new_shapes]


class ProceduralTab:
    def __init__(self, parent, app):
        self.app = app
        self.previous: Dict[str, List[int]] = {"road": [], "building": []}
        self._build(parent)

    def _entry(self, parent, row, label, default, width=18):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=3, pady=2)
        var = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="w", padx=4, pady=2)
        return var

    def _build(self, parent):
        sub = ttk.Notebook(parent)
        sub.pack(fill="both", expand=True)
        road = ttk.Frame(sub, padding=8)
        building = ttk.Frame(sub, padding=8)
        sub.add(road, text="Roads")
        sub.add(building, text="Buildings")
        self._build_road(road)
        self._build_building(building)

    def _build_road(self, parent):
        ttk.Label(parent, text="Path waypoints (local X, Z), one point per line", font=("TkDefaultFont", 9, "bold")).pack(anchor="w")
        self.road_path = tk.Text(parent, height=5, width=34, wrap="none")
        self.road_path.pack(fill="x", pady=(2, 6))
        self.road_path.insert("1.0", "-60, 0\n0, 0\n0, 60")
        fields = ttk.LabelFrame(parent, text="Road dimensions and origin", padding=6)
        fields.pack(fill="x", pady=3)
        self.road_origin = self._entry(fields, 0, "Origin offset X, Y, Z", "0, 0, 0", width=22)
        self.road_y = self._entry(fields, 1, "Top surface Y (local)", "0")
        self.road_width = self._entry(fields, 2, "Width", "12")
        self.road_thickness = self._entry(fields, 3, "Thickness", "0.6")
        self.road_colour = self._entry(fields, 4, "RGB colour", "70, 70, 70", width=22)
        ttk.Label(fields, text="Waypoint path follows").grid(row=5, column=0, sticky="w", padx=3, pady=2)
        self.road_alignment = tk.StringVar(value="Centreline")
        ttk.Combobox(fields, textvariable=self.road_alignment,
                     values=("Centreline", "Left outer edge", "Right outer edge"), state="readonly", width=16).grid(
                         row=5, column=1, sticky="w", padx=4, pady=2)
        self.road_lanes = self._entry(fields, 6, "Number of lanes", "2")
        self.road_markings = tk.BooleanVar(value=True)
        ttk.Checkbutton(parent, text="Singapore-style white lane dividers and solid edge lines",
                        variable=self.road_markings).pack(anchor="w", pady=2)
        self.road_yellow = tk.BooleanVar(value=False)
        ttk.Checkbutton(parent, text="Add double-yellow no-stopping edge lines",
                        variable=self.road_yellow).pack(anchor="w", pady=2)
        self.road_replace = tk.BooleanVar(value=True)
        ttk.Checkbutton(parent, text="Replace the previous generated road", variable=self.road_replace).pack(anchor="w", pady=3)
        ttk.Button(parent, text="Generate road", command=self.generate_road).pack(anchor="w", pady=4)
        ttk.Label(parent, text="A straight run is one road slab (even with intermediate collinear waypoints). "
                  "The origin offset moves the complete path in X/Y/Z. Bends receive corner joins; markings include broken white lane dividers and continuous white edge lines.",
                  foreground="#555555", wraplength=340).pack(anchor="w")

    def _build_building(self, parent):
        """Create the scrollable, style-driven procedural building settings."""
        actions = ttk.Frame(parent, padding=(6, 5))
        actions.pack(side="bottom", fill="x")
        self.build_replace = tk.BooleanVar(value=True)
        ttk.Checkbutton(actions, text="Replace previous generated building",
                        variable=self.build_replace).pack(side="left", padx=(0, 8))
        self.build_generate_button = ttk.Button(actions, text="Generate building",
            style="Accent.TButton", command=self.generate_building)
        self.build_generate_button.pack(side="right", padx=3, pady=2)

        scroll_host = ttk.Frame(parent)
        scroll_host.pack(side="top", fill="both", expand=True)
        colours = getattr(self.app, "_theme_colours", {})
        self.build_scroll_canvas = tk.Canvas(scroll_host, highlightthickness=0,
            borderwidth=0, background=colours.get("bg", "#f2f2f2"))
        scrollbar = ttk.Scrollbar(scroll_host, orient="vertical", command=self.build_scroll_canvas.yview)
        self.build_scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.build_scroll_canvas.pack(side="left", fill="both", expand=True)
        content = ttk.Frame(self.build_scroll_canvas, padding=(6, 4, 6, 8))
        self._build_scroll_window = self.build_scroll_canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: self.build_scroll_canvas.configure(
            scrollregion=self.build_scroll_canvas.bbox("all")))
        self.build_scroll_canvas.bind("<Configure>", lambda event: self.build_scroll_canvas.itemconfigure(
            self._build_scroll_window, width=event.width))

        def combo(parent_frame, row, label, var_name, default, values, width=19):
            ttk.Label(parent_frame, text=label).grid(row=row, column=0, sticky="w", padx=3, pady=2)
            variable = tk.StringVar(value=default)
            box = ttk.Combobox(parent_frame, textvariable=variable, values=values,
                               state="readonly", width=width)
            box.grid(row=row, column=1, sticky="w", padx=4, pady=2)
            setattr(self, var_name, variable)
            return box

        footprint = ttk.LabelFrame(content, text="Architecture and footprint", padding=6)
        footprint.pack(fill="x", pady=3)
        combo(footprint, 0, "Architectural style", "build_style", "Generic configurable",
              ("Modern institutional", "Older / rundown", "Industrial / warehouse", "Generic configurable", "Random combination"))
        combo(footprint, 1, "Footprint", "build_footprint", "Rectangular",
              ("Rectangular", "L-shaped", "U-shaped", "Random"))
        self.build_origin = self._entry(footprint, 2, "Origin / bottom centre X,Y,Z", "0, 0, 0", width=22)
        self.build_width = self._entry(footprint, 3, "Maximum length X", "40")
        self.build_depth = self._entry(footprint, 4, "Maximum width Z", "36")
        self.build_floors = self._entry(footprint, 5, "Number of floors", "2")
        self.build_floor_height = self._entry(footprint, 6, "Floor-to-floor height", "12")

        construction = ttk.LabelFrame(content, text="Construction and access", padding=6)
        construction.pack(fill="x", pady=3)
        self.build_wall = self._entry(construction, 0, "Wall thickness", "1")
        self.build_floor = self._entry(construction, 1, "Floor slab thickness", "1")
        self.build_ceiling = self._entry(construction, 2, "Ceiling thickness", "1")
        self.build_corridor = self._entry(construction, 3, "Clear corridor width", "15")
        self.build_door_width = self._entry(construction, 4, "Main doorway width", "5")
        self.build_door_height = self._entry(construction, 5, "Main doorway height", "8")
        self.build_room_door = self._entry(construction, 6, "Internal doorway width", "5")
        self.build_stair_width = self._entry(construction, 7, "Clear stair width", "4.2")
        self.build_stair_depth = self._entry(construction, 8, "Stair tread depth", "1.6")
        self.build_stair_riser = self._entry(construction, 9, "Maximum stair riser", "0.8")
        combo(construction, 10, "Staircase layout", "build_stair_type", "Random",
              ("Random", "Straight", "L-shaped", "U-shaped"))
        ttk.Label(construction, text="Stairways connect each floor; minimum headroom is 6.6 studs. Doorways are left open (no panels or frames).",
                  foreground="#555555", wraplength=360).grid(row=11, column=0, columnspan=2, sticky="w", padx=3, pady=3)

        rooms = ttk.LabelFrame(content, text="Interior rooms and density", padding=6)
        rooms.pack(fill="x", pady=3)
        combo(rooms, 0, "Floor layout", "build_room_layout", "Hybrid",
              ("Hybrid", "Random", "Center-fed", "Corner-fed", "Mixed"))
        self.build_room_seed = self._entry(rooms, 1, "Random seed", "1")
        ttk.Button(rooms, text="New random seed", command=self.randomise_room_seed).grid(row=1, column=2, sticky="w", padx=3)
        combo(rooms, 2, "Room distribution", "build_room_distribution", "Institutional",
              ("Residential", "Institutional", "Industrial", "Custom"))
        combo(rooms, 3, "Room shapes", "build_room_shape", "Random",
              ("Random", "Rectangular", "L-shaped", "Irregular"))
        self.build_density_min = self._entry(rooms, 4, "Minimum room density (0–1)", "0.35")
        self.build_density_max = self._entry(rooms, 5, "Maximum room density (0–1)", "0.75")
        self.build_room_weights = self._entry(rooms, 6, "Custom weights (type=weight, ...)",
            "small=1,standard=3,large=1,office=2,classroom=2,storage=1,kitchen=1,bathroom=1,hall=1,lobby=1", width=42)
        ttk.Label(rooms, text="Eligible room categories depend on architectural style: small, standard, large, office, classroom, storage, kitchen, bathroom, hall and lobby.",
                  foreground="#555555", wraplength=360).grid(row=7, column=0, columnspan=3, sticky="w", padx=3, pady=3)

        exterior = ttk.LabelFrame(content, text="Windows and roof", padding=6)
        exterior.pack(fill="x", pady=3)
        combo(exterior, 0, "Windows", "build_window_mode", "Consistent spacing",
              ("No windows", "Random exterior windows", "Consistent spacing"))
        self.build_window_min_w = self._entry(exterior, 1, "Window minimum width", "3")
        self.build_window_max_w = self._entry(exterior, 2, "Window maximum width", "6")
        self.build_window_min_h = self._entry(exterior, 3, "Window minimum height", "2.5")
        self.build_window_max_h = self._entry(exterior, 4, "Window maximum height", "4")
        combo(exterior, 5, "Roof style", "build_roof_style", "Flat",
              ("Flat", "Sloped", "Flat with parapet", "Random"))
        self.build_roof = self._entry(exterior, 6, "Roof thickness", "1")

        colours_frame = ttk.LabelFrame(content, text="Colours (RGB)", padding=6)
        colours_frame.pack(fill="x", pady=3)
        self.build_wall_colour = self._entry(colours_frame, 0, "Plain concrete walls", "178, 178, 172", width=22)
        self.build_roof_colour = self._entry(colours_frame, 1, "Floors / roof / stairs", "88, 90, 92", width=22)
        self.build_window_colour = self._entry(colours_frame, 2, "Window glass", "105, 170, 210", width=22)
        ttk.Label(content,
            text="All random decisions are controlled by the seed. The generator creates architectural geometry only: no furniture or decorative interior props.",
            foreground="#555555", wraplength=360).pack(anchor="w", pady=(3, 8))

        def _scroll_with_wheel(event):
            if getattr(event, "num", None) == 4:
                self.build_scroll_canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                self.build_scroll_canvas.yview_scroll(1, "units")
            elif getattr(event, "delta", 0):
                direction = -1 if event.delta > 0 else 1
                self.build_scroll_canvas.yview_scroll(max(1, abs(int(event.delta / 120))) * direction, "units")
            return "break"

        def _bind_mousewheel_tree(widget):
            widget.bind("<MouseWheel>", _scroll_with_wheel, add="+")
            widget.bind("<Button-4>", _scroll_with_wheel, add="+")
            widget.bind("<Button-5>", _scroll_with_wheel, add="+")
            for child in widget.winfo_children():
                _bind_mousewheel_tree(child)
        _bind_mousewheel_tree(content)

    def set_theme(self, mode):
        """Keep the scrollable building panel in sync with the application theme."""
        if hasattr(self, "build_scroll_canvas"):
            colours = getattr(self.app, "_theme_colours", {})
            self.build_scroll_canvas.configure(background=colours.get("bg", "#f2f2f2"))

    def apply_building_preset(self, _event=None):
        """Kept as a compatibility hook; architectural styles do not load presets."""
        return None

    def generate_road(self):
        try:
            params = RoadParams(
                points=parse_waypoints(self.road_path.get("1.0", "end-1c")),
                surface_y=parse_float(self.road_y.get(), "road surface Y"),
                width=parse_float(self.road_width.get(), "road width"),
                thickness=parse_float(self.road_thickness.get(), "road thickness"),
                colour=_numbers(self.road_colour.get(), 3, "road colour"),
                path_alignment={"Centreline": "centreline", "Left outer edge": "left_edge",
                                "Right outer edge": "right_edge"}[self.road_alignment.get()],
                origin=_numbers(self.road_origin.get(), 3, "road origin offset"),
                lane_count=parse_float(self.road_lanes.get(), "lane count"),
                markings=self.road_markings.get(),
                yellow_kerb_lines=self.road_yellow.get(),
            )
            specs = generate_road_specs(params)
            self.previous["road"] = _add_specs(self.app, specs, self.previous["road"], self.road_replace.get())
            self.app.set_status(f"Generated road: {len(specs)} surface and marking parts, {len(specs) * 4} commands.")
        except (ValidationError, ValueError, TypeError) as exc:
            self.app.set_status(f"Road generation error: {exc}")

    def randomise_room_seed(self):
        import random
        self.build_room_seed.set(str(random.randrange(1, 1_000_000)))

    def generate_building(self):
        try:
            style_map = {
                "Modern institutional": "institutional", "Older / rundown": "rundown",
                "Industrial / warehouse": "industrial", "Generic configurable": "generic",
                # Keep the older display label accepted too, so saved/custom UI state
                # from earlier builds does not make the Generate button fail.
                "Generic": "generic", "Random combination": "random",
            }
            footprint_map = {"Rectangular": "rectangular", "L-shaped": "l_shaped",
                             "U-shaped": "u_shaped", "Random": "random"}
            roof_map = {"Flat": "flat", "Sloped": "sloped",
                        "Flat with parapet": "flat_parapet", "Random": "random"}
            window_map = {"No windows": "none", "Random exterior windows": "random",
                          "Consistent spacing": "consistent", "Consistent": "consistent"}
            room_distribution_map = {"Residential": "residential", "Institutional": "institutional",
                                     "Industrial": "industrial", "Custom": "custom"}
            room_shape_map = {"Random": "random", "Rectangular": "rectangular",
                              "L-shaped": "l_shaped", "Irregular": "irregular"}
            layout_map = {"Hybrid": "hybrid", "Random": "random", "Center-fed": "center_fed",
                          "Corner-fed": "corner_fed", "Mixed": "mixed"}
            stair_map = {"Random": "random", "Straight": "straight", "L-shaped": "l_shaped",
                         "U-shaped": "u_shaped"}
            params = BuildingParams(
                origin=_numbers(self.build_origin.get(), 3, "building origin"),
                architectural_style=style_map[self.build_style.get()],
                footprint=footprint_map[self.build_footprint.get()],
                width=parse_float(self.build_width.get(), "maximum building length X"),
                depth=parse_float(self.build_depth.get(), "maximum building width Z"),
                floors=parse_float(self.build_floors.get(), "building floors"),
                floor_height=parse_float(self.build_floor_height.get(), "floor-to-floor height"),
                wall_thickness=parse_float(self.build_wall.get(), "wall thickness"),
                floor_thickness=parse_float(self.build_floor.get(), "floor thickness"),
                ceiling_thickness=parse_float(self.build_ceiling.get(), "ceiling thickness"),
                roof_thickness=parse_float(self.build_roof.get(), "roof thickness"),
                door_width=parse_float(self.build_door_width.get(), "main doorway width"),
                door_height=parse_float(self.build_door_height.get(), "main doorway height"),
                room_door_width=parse_float(self.build_room_door.get(), "internal doorway width"),
                corridor_width=parse_float(self.build_corridor.get(), "clear corridor width"),
                stair_width=parse_float(self.build_stair_width.get(), "stair width"),
                stair_tread_depth=parse_float(self.build_stair_depth.get(), "stair tread depth"),
                max_stair_riser=parse_float(self.build_stair_riser.get(), "maximum stair riser"),
                staircase_type=stair_map[self.build_stair_type.get()],
                room_layout=layout_map[self.build_room_layout.get()],
                room_seed=parse_float(self.build_room_seed.get(), "random seed"),
                room_distribution=room_distribution_map[self.build_room_distribution.get()],
                room_shape_mode=room_shape_map[self.build_room_shape.get()],
                room_weights=self.build_room_weights.get(),
                density_min=parse_float(self.build_density_min.get(), "minimum room density"),
                density_max=parse_float(self.build_density_max.get(), "maximum room density"),
                window_mode=window_map[self.build_window_mode.get()],
                window_min_width=parse_float(self.build_window_min_w.get(), "minimum window width"),
                window_max_width=parse_float(self.build_window_max_w.get(), "maximum window width"),
                window_min_height=parse_float(self.build_window_min_h.get(), "minimum window height"),
                window_max_height=parse_float(self.build_window_max_h.get(), "maximum window height"),
                roof_style=roof_map[self.build_roof_style.get()],
                wall_colour=_numbers(self.build_wall_colour.get(), 3, "wall colour"),
                roof_colour=_numbers(self.build_roof_colour.get(), 3, "roof colour"),
                window_colour=_numbers(self.build_window_colour.get(), 3, "window colour"),
            )
            specs = generate_building_specs(params)
            self.previous["building"] = _add_specs(self.app, specs, self.previous["building"], self.build_replace.get())
            self.app.set_status(f"Generated building: {len(specs)} parts ({params.floors} floors), {len(specs) * 4} commands.")
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            self.app.set_status(f"Building generation error: {exc}")


def install_procedural_tab(app, text: str = "Procedural") -> ProceduralTab:
    """Install the procedural tools as a tab beside the app's existing tabs."""
    notebook = _find_notebook(app)
    if notebook is not None:
        frame = ttk.Frame(notebook, padding=6)
        notebook.add(frame, text=text)
    else:
        window = tk.Toplevel(app)
        window.title("Procedural Generators")
        frame = ttk.Frame(window, padding=8)
        frame.pack(fill="both", expand=True)
    return ProceduralTab(frame, app)
