"""Interactive 3D preview (matplotlib mplot3d).

World space is Y-up.  matplotlib's 3D axes are Z-up, so every point goes through
coordinate_system.world_to_render() and the axis labels/ticks are mapped back:
  render X  = world X
  render Y  = world -Z   (tick labels are negated so they show world Z)
  render Z  = world Y    (vertical, labelled "Y (up)")

``draw_scene`` has no GUI dependency, so it can be tested with the Agg backend.
``PreviewPanel`` embeds it in tkinter: left-drag orbit, right-drag or wheel zoom,
middle-drag pan, left-click select.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from coordinate_system import world_to_render
from dimension_calculator import compute_bounds
from model import Model, ResolvedShape, resolve_model

AXIS_COLORS = {"X": "#d62728", "Y": "#2ca02c", "Z": "#1f77b4"}
LIGHT_DIR = np.array([0.35, 0.9, 0.45])
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)


# ------------------------------------------------------------------ pure helpers
def ground_grid_lines(lo, hi, y_level: float, step: float) -> List[tuple]:
    """Grid lines in the XZ plane at world height ``y_level`` (world coordinates)."""
    x0, x1 = np.floor(lo[0] / step) * step, np.ceil(hi[0] / step) * step
    z0, z1 = np.floor(lo[2] / step) * step, np.ceil(hi[2] / step) * step
    lines = []
    for x in np.arange(x0, x1 + step * 0.5, step):
        lines.append(((x, y_level, z0), (x, y_level, z1)))
    for z in np.arange(z0, z1 + step * 0.5, step):
        lines.append(((x0, y_level, z), (x1, y_level, z)))
    return lines


def nice_step(extent: float) -> float:
    """Round grid spacing (1, 2, 5 x 10^n) giving roughly 10 divisions."""
    raw = max(extent, 1e-9) / 10.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def bbox_edges(lo, hi) -> List[tuple]:
    c = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    edges = []
    for i, a in enumerate(c):
        for j, b in enumerate(c):
            if i < j and sum(p != q for p, q in zip(a, b)) == 1:
                edges.append((a, b))
    return edges


def face_shade(polygon_world: np.ndarray) -> float:
    n = np.cross(polygon_world[1] - polygon_world[0], polygon_world[2] - polygon_world[0])
    length = np.linalg.norm(n)
    if length == 0:
        return 1.0
    return 0.55 + 0.45 * max(0.0, float(np.dot(n / length, LIGHT_DIR)))


def scene_extent(resolved: Sequence[ResolvedShape]):
    b = compute_bounds(resolved)
    if b is None:
        return np.array([-5.0, 0.0, -5.0]), np.array([5.0, 10.0, 5.0])
    lo, hi = b
    lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)  # keep the origin axes in view
    return lo, hi


def project_points(ax, points_world) -> np.ndarray:
    """World points -> display pixel coordinates (for click picking)."""
    r = world_to_render(points_world)
    x2, y2, _ = proj3d.proj_transform(r[:, 0], r[:, 1], r[:, 2], ax.get_proj())
    return ax.transData.transform(np.column_stack([x2, y2]))


def pick_shape(ax, resolved: Sequence[ResolvedShape], px: float, py: float, radius: float = 40.0) -> Optional[int]:
    """uid of the shape whose bounding-box centre or vertices are nearest the click."""
    best, best_d = None, radius
    for r in resolved:
        pts = np.vstack([r.mesh.vertices, np.asarray(r.position)[None, :]])
        d = np.min(np.hypot(*(project_points(ax, pts) - np.array([px, py])).T))
        if d < best_d:
            best, best_d = r.uid, d
    return best


# ------------------------------------------------------------------ drawing
def draw_scene(
    ax,
    resolved: Sequence[ResolvedShape],
    selected_uid: Optional[int] = None,
    show_grid: bool = True,
    show_bbox: bool = True,
    keep_view: bool = True,
    dark_theme: bool = True,
) -> None:
    view = (ax.elev, ax.azim) if keep_view else (22.0, -62.0)
    ax.clear()
    face = "#282828" if dark_theme else "#ffffff"
    foreground = "#e6e6e6" if dark_theme else "#222222"
    pane = (0.13, 0.13, 0.13, 1.0) if dark_theme else (0.96, 0.96, 0.96, 1.0)
    ax.set_facecolor(face)
    ax.figure.set_facecolor(face)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color(foreground)
        axis.set_tick_params(colors=foreground)
        try:
            axis.pane.set_facecolor(pane)
            axis.pane.set_edgecolor("#666666" if dark_theme else "#cccccc")
        except Exception:
            pass
    lo, hi = scene_extent(resolved)
    span = float(max(hi - lo)) or 1.0
    centre = (lo + hi) / 2.0
    half = span / 2.0 * 1.15
    # equal proportions on all three axes
    wlo, whi = centre - half, centre + half
    rlo = world_to_render(np.array([wlo[0], wlo[1], whi[2]]))  # render y = -world z
    rhi = world_to_render(np.array([whi[0], whi[1], wlo[2]]))
    ax.set_xlim(rlo[0], rhi[0])
    ax.set_ylim(rlo[1], rhi[1])
    ax.set_zlim(rlo[2], rhi[2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=view[0], azim=view[1])

    ax.set_xlabel("X")
    ax.set_ylabel("Z (depth)")
    ax.set_zlabel("Y (up)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{(-v) + 0.0:g}"))

    ground_y = float(min(lo[1], 0.0))
    if show_grid:
        step = nice_step(span)
        gl = np.array(ground_grid_lines(wlo, whi, ground_y, step), dtype=float)
        ax.add_collection3d(
            Line3DCollection(world_to_render(gl.reshape(-1, 3)).reshape(-1, 2, 3), colors="#b0b0b0", linewidths=0.5)
        )

    # axis indicator at the world origin
    length = span * 0.25
    for name, vec in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
        end = np.array(vec, dtype=float) * length
        p = world_to_render(np.array([[0, 0, 0], end]))
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=AXIS_COLORS[name], linewidth=2.5)
        ax.text(p[1, 0], p[1, 1], p[1, 2], name, color=AXIS_COLORS[name], fontweight="bold")

    # shapes
    for r in resolved:
        polys_world = r.mesh.polygons()
        base = np.array(r.color, dtype=float) / 255.0
        colors = [np.clip(base * face_shade(p), 0, 1) for p in polys_world]
        selected = r.uid == selected_uid
        coll = Poly3DCollection(
            [world_to_render(p) for p in polys_world],
            facecolors=colors,
            edgecolors="#ff7f0e" if selected else "#202020",
            linewidths=2.4 if selected else 0.6,
            alpha=1.0,
        )
        ax.add_collection3d(coll)

    # whole-model bounding box (world axis aligned, from transformed geometry)
    b = compute_bounds(resolved)
    if show_bbox and b is not None:
        edges = np.array(bbox_edges(*b), dtype=float)
        ax.add_collection3d(
            Line3DCollection(
                world_to_render(edges.reshape(-1, 3)).reshape(-1, 2, 3),
                colors="#7f3fbf",
                linewidths=1.0,
                linestyles="dashed",
            )
        )


def render_to_png(model: Model, path: str, selected_uid=None, size=(7, 6), dpi=100) -> None:
    fig = Figure(figsize=size, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    draw_scene(ax, resolve_model(model), selected_uid, keep_view=False)
    fig.savefig(path)


# ------------------------------------------------------------------ tkinter widget
try:  # pragma: no cover - depends on tkinter being installed
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    class PreviewPanel(tk.Frame):
        """Embeds the 3D axes and handles selection clicks."""

        CLICK_PIXELS = 4

        def __init__(self, master, model: Model, on_select=None):
            super().__init__(master)
            self.model = model
            self.on_select = on_select
            self.selected_uid: Optional[int] = None
            self.show_grid = True
            self.show_bbox = True
            self.dark_theme = False
            self.figure = Figure(figsize=(6, 5), dpi=100, facecolor="#ffffff")
            self.ax = self.figure.add_subplot(111, projection="3d", facecolor="#ffffff")
            self.canvas = FigureCanvasTkAgg(self.figure, master=self)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            # left rotate, middle pan, right zoom
            self.ax.mouse_init(rotate_btn=1, pan_btn=2, zoom_btn=3)
            self._press = None
            self.canvas.mpl_connect("button_press_event", self._on_press)
            self.canvas.mpl_connect("button_release_event", self._on_release)
            self.canvas.mpl_connect("scroll_event", self._on_scroll)
            self._first = True
            self.refresh()

        def refresh(self) -> None:
            draw_scene(
                self.ax,
                resolve_model(self.model),
                self.selected_uid,
                self.show_grid,
                self.show_bbox,
                keep_view=not self._first,
                dark_theme=self.dark_theme,
            )
            self._first = False
            self.canvas.draw_idle()

        def select(self, uid: Optional[int]) -> None:
            self.selected_uid = uid
            self.refresh()

        def set_theme(self, dark: bool) -> None:
            self.dark_theme = bool(dark)
            self.configure(bg="#242424" if dark else "#f2f2f2")
            self.refresh()

        def _on_press(self, event) -> None:
            if event.button == 1:
                self._press = (event.x, event.y)

        def _on_release(self, event) -> None:
            if event.button != 1 or self._press is None:
                return
            moved = np.hypot(event.x - self._press[0], event.y - self._press[1])
            self._press = None
            if moved > self.CLICK_PIXELS:
                return  # it was an orbit drag, not a click
            uid = pick_shape(self.ax, resolve_model(self.model), event.x, event.y)
            if self.on_select:
                self.on_select(uid)

        def _on_scroll(self, event) -> None:
            factor = 0.9 if event.button == "up" else 1.1
            for getter, setter in (
                (self.ax.get_xlim, self.ax.set_xlim),
                (self.ax.get_ylim, self.ax.set_ylim),
                (self.ax.get_zlim, self.ax.set_zlim),
            ):
                lo, hi = getter()
                mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * factor
                setter(mid - half, mid + half)
            self.canvas.draw_idle()

except Exception:  # tkinter missing: tests and command-line use still work
    PreviewPanel = None  # type: ignore
