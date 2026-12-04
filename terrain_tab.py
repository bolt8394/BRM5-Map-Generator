"""The "Terrain" tab for the shape builder: random low-poly terrain shell from a cuboid volume.

Hook it in with ONE line at the end of ``App.__init__`` in main.pyw:

    from terrain_tab import install_terrain_tab; install_terrain_tab(self)

It finds the existing tab strip itself (or opens its own small window if there is none) and talks to the app only
through ``app.model`` (add_many / shapes / config), ``app.set_status`` and ``app.selected_uid``.
"""
from __future__ import annotations

import random
from typing import Iterable, List, Optional, Sequence

import terrain_generator as tg
from validation import ValidationError

try:  # the pure functions below work without a display
    import tkinter as tk
    from tkinter import ttk
except Exception:  # pragma: no cover
    tk = ttk = None  # type: ignore


# --------------------------------------------------------------------------- pure helpers (tested)
def describe(params: "tg.TerrainParams") -> str:
    """One line for the live preview of the sizing: grid, polygons, parts and commands."""
    nx, nz, polys, upper = tg.estimate_parts(params)
    if params.kind == tg.WEDGE_KIND:
        return (f"{nx} x {nz} cells = {polys} triangles -> about {upper} wedges "
                f"(up to {upper * 4} commands)")
    return f"{nx} x {nz} cells = {polys} cuboids ({polys * 4} commands)"


def centre_start(centre, anchor, scale: float):
    """Start coordinates that make the terrain centre come out at ``centre`` in the final commands.

    The pipeline exports ``start + scale * (position - anchor)``; solving that for the terrain's centre
    (which sits at ``centre`` in model space) gives ``start = centre - scale * (centre - anchor)``.
    With scale 1 that is simply the anchor, so exported numbers equal the typed ones; with another scale
    the terrain grows or shrinks around its centre, which stays where it was typed.
    """
    return tuple(float(c - scale * (c - a)) for c, a in zip(centre, anchor))


def exported_centre(model, centre):
    """Where the terrain centre ends up in the final commands for the model's current Start and Scale."""
    anchor = model.anchor()
    return tuple(float(st + model.scale * (c - a)) for st, c, a in zip(model.start, centre, anchor))


def add_terrain_to_model(model, result: "tg.TerrainResult", previous_uids: Iterable[int] = (), replace_all: bool = False,
                         centre=None) -> List[int]:
    """Put the terrain into the model with ONE change notification; returns the new shapes' uids.

    The previous terrain (``previous_uids``) is removed in the same step, or the whole model when
    ``replace_all``.  If adding fails the model is left exactly as it was.
    """
    kind = "wedge" if result.wedges else "cuboid"
    specs = result.wedges or result.cuboids
    if not specs:
        raise ValidationError("the terrain came out empty")
    old = list(model.shapes)
    drop = set(previous_uids)
    model.shapes = [] if replace_all else [s for s in old if s.uid not in drop]
    try:
        new = model.add_many(kind, specs)
    except Exception:
        model.shapes = old
        raise
    if centre is not None:  # make the terrain centre land on ``centre`` in the exported commands
        model.start = centre_start(centre, model.anchor(), model.scale)
    return [s.uid for s in new]


def _find_notebook(widget) -> Optional[object]:
    """The first ttk.Notebook under ``widget`` (depth first), or None."""
    if ttk is None:
        return None
    for child in widget.winfo_children():
        if isinstance(child, ttk.Notebook):
            return child
        found = _find_notebook(child)
        if found is not None:
            return found
    return None


# --------------------------------------------------------------------------- the tab
class TerrainTab:
    DEFAULTS = {
        "volume": "100, 30, 100", "centre": "0, 0, 0", "polys": "300", "seed": "1", "roughness": "50",
        "hill": "50", "jitter": "25", "floor": "15", "thickness": "0", "colour": "74, 124, 58",
    }

    def __init__(self, parent, app):
        self.app = app
        self.previous: List[int] = []
        self.v = {k: tk.StringVar(value=val) for k, val in self.DEFAULTS.items()}
        self.kind = tk.StringVar(value=tg.WEDGE_KIND)
        self.colour_mode = tk.StringVar(value="height")
        self.landform = tk.StringVar(value="rolling")
        self.biome = tk.StringVar(value="temperate")
        self.replace_prev = tk.BooleanVar(value=True)
        self.replace_all = tk.BooleanVar(value=False)
        self.centre_out = tk.BooleanVar(value=True)
        self.info = tk.StringVar()
        self.message = tk.StringVar()
        self.notes = tk.StringVar()
        self._build(parent)
        for var in (*self.v.values(), self.kind, self.landform, self.biome):
            var.trace_add("write", lambda *_: self.update_info())
        self.update_info()

    # ---- layout
    def _row(self, parent, row, label, key, width=22, hint=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=self.v[key], width=width).grid(row=row, column=1, sticky="w", padx=4)
        if hint:
            ttk.Label(parent, text=hint, foreground="#666666").grid(row=row, column=2, sticky="w")

    def _build(self, parent):
        vol = ttk.LabelFrame(parent, text="Terrain volume (a cuboid the terrain must fit in)", padding=6)
        vol.pack(fill="x", pady=3)
        self._row(vol, 0, "Width x, Height y, Depth z", "volume")
        self._row(vol, 1, "Origin / bottom centre X, Y, Z", "centre")

        mk = ttk.LabelFrame(parent, text="Build the surface from", padding=6)
        mk.pack(fill="x", pady=3)
        ttk.Radiobutton(mk, text="Wedges (each triangle = 1-2 wedges)", value=tg.WEDGE_KIND, variable=self.kind).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(mk, text="Cuboids (each cell = 1 tilted slab)", value=tg.CUBOID_KIND, variable=self.kind).grid(row=1, column=0, columnspan=3, sticky="w")
        self._row(mk, 2, "Polygons", "polys", width=10, hint="triangles (wedges) or cells (cuboids)")
        ttk.Label(mk, textvariable=self.info, wraplength=420, foreground="#245a8d").grid(row=3, column=0, columnspan=3, sticky="w", pady=2)

        sh = ttk.LabelFrame(parent, text="Shape of the land", padding=6)
        sh.pack(fill="x", pady=3)
        ttk.Label(sh, text="Seed").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(sh, textvariable=self.v["seed"], width=10).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Button(sh, text="Random", width=8, command=self.randomise).grid(row=0, column=2, sticky="w")
        self._row(sh, 1, "Roughness %", "roughness", width=10, hint="0 smooth .. 100 rugged")
        self._row(sh, 2, "Hill size %", "hill", width=10, hint="of the longer side")
        self._row(sh, 3, "Jitter %", "jitter", width=10, hint="irregular triangles (wedges), max 35")
        self._row(sh, 4, "Lowest point %", "floor", width=10, hint="of the volume height")
        self._row(sh, 5, "Thickness", "thickness", width=10, hint="0 = automatic")
        ttk.Label(sh, text="Landform").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Combobox(sh, textvariable=self.landform, values=tg.LANDFORMS, state="readonly", width=16).grid(row=6, column=1, sticky="w", padx=4)
        ttk.Label(sh, text="Rolling, mountains, plateau or island", foreground="#666666").grid(row=6, column=2, sticky="w")

        co = ttk.LabelFrame(parent, text="Colour", padding=6)
        ttk.Label(co, text="Biome palette").grid(row=0, column=2, sticky="w", padx=4)
        ttk.Combobox(co, textvariable=self.biome, values=tuple(tg.BIOME_PALETTES), state="readonly", width=12).grid(row=0, column=3, sticky="w")
        co.pack(fill="x", pady=3)
        ttk.Radiobutton(co, text="By height", value="height", variable=self.colour_mode).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(co, text="One colour", value="single", variable=self.colour_mode).grid(row=2, column=0, sticky="w")
        ttk.Entry(co, textvariable=self.v["colour"], width=16).grid(row=2, column=1, sticky="w", padx=4)

        ttk.Checkbutton(parent, text="Replace the previous terrain when generating again", variable=self.replace_prev).pack(anchor="w")
        ttk.Checkbutton(parent, text="Replace everything in the model", variable=self.replace_all).pack(anchor="w")
        ttk.Checkbutton(parent, text="Place the terrain origin at the typed coordinates in output commands (sets Start)",
                        variable=self.centre_out).pack(anchor="w")
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=4)
        ttk.Button(bar, text="Generate terrain", command=self.generate).pack(side="left", padx=2)
        ttk.Button(bar, text="New seed + generate", command=lambda: (self.randomise(), self.generate())).pack(side="left", padx=2)
        self.progress = ttk.Progressbar(parent, maximum=1.0)
        self.progress.pack(fill="x")
        ttk.Label(parent, textvariable=self.message, foreground="#a00000", wraplength=440).pack(anchor="w")
        ttk.Label(parent, textvariable=self.notes, foreground="#555555", wraplength=440).pack(anchor="w")

    # ---- reading the fields
    def _params(self) -> "tg.TerrainParams":
        w, h, d = tg._numbers(self.v["volume"].get(), 3, "volume")
        high_side = "+z"
        try:
            high_side = self.app.model.config.wedge.high_side
        except Exception:
            pass
        return tg.parse_inputs(
            w, h, d, self.v["polys"].get(), self.kind.get(), self.v["seed"].get(), self.v["roughness"].get(),
            self.v["hill"].get(), self.v["jitter"].get(), self.v["floor"].get(), self.v["thickness"].get(),
            self.colour_mode.get(), self.v["colour"].get(), self.v["centre"].get(), high_side, self.landform.get(), self.biome.get(),
        )

    def update_info(self) -> None:
        try:
            self.info.set(describe(self._params()))
        except (ValidationError, ValueError) as exc:
            self.info.set(f"({exc})")

    def randomise(self) -> None:
        self.v["seed"].set(str(random.randrange(1, 1_000_000)))

    # ---- action
    def generate(self) -> None:
        self.message.set("")
        self.notes.set("")
        try:
            params = self._params()
            result = tg.generate_terrain(params, progress=self._tick)
            prev = self.previous if self.replace_prev.get() else ()
            self.app.selected_uid = None
            self.previous = add_terrain_to_model(self.app.model, result, prev, self.replace_all.get(),
                                                 params.centre if self.centre_out.get() else None)
        except (ValidationError, ValueError) as exc:
            self.message.set(str(exc))
            self.progress.configure(value=0)
            return
        self.notes.set(" ".join(result.notes))
        what = "wedges" if result.wedges else "cuboids"
        text = (f"Terrain: {result.polys} polygons -> {result.parts} {what} ({result.commands} commands), "
                f"seed {params.seed}.")
        if self.centre_out.get():
            ex = exported_centre(self.app.model, params.centre)
            text += " Terrain centre in the commands: " + ", ".join(f"{v:g}" for v in ex) + "."
        self.app.set_status(text)

    def _tick(self, fraction: float) -> None:
        self.progress.configure(value=fraction)
        try:
            self.progress.update_idletasks()
        except Exception:
            pass


def install_terrain_tab(app, text: str = "Terrain") -> "TerrainTab":
    """Add the Terrain tab next to the app's existing tabs (own window if no tab strip is found)."""
    notebook = _find_notebook(app)
    if notebook is not None:
        frame = ttk.Frame(notebook, padding=6)
        notebook.add(frame, text=text)
    else:
        window = tk.Toplevel(app)
        window.title("Terrain Generator")
        frame = ttk.Frame(window, padding=8)
        frame.pack(fill="both", expand=True)
    return TerrainTab(frame, app)
