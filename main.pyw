"""3D Shape Builder and Studio Console Command Generator - CustomTkinter GUI.

Run:  pythonw main.pyw  (Windows; install requirements.txt first)
"""
from __future__ import annotations

import dataclasses
import json
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")

from command_generator import commands_to_text, generate_commands
from config import CUBOID, CYLINDER, UNVERIFIED_ASSUMPTIONS, WEDGE, AppConfig
from dimension_calculator import compute_dimensions, scale_for_target
from mesh_simplify import parse_reduction_inputs
from model import Model
from preview import PreviewPanel
from run_estimate import estimate_run_seconds, format_duration
from stl_import import MAX_DIVISIONS, import_stl, parse_stl
from triangle_wedges import import_triangles, shift_to_origin, triangle_to_wedges
from terminal_automation import (
    AutomationError,
    AutomationUnavailable,
    Executor,
    KeyboardLibraryKeyboard,
    PyAutoGUIKeyboard,
    PyDirectInputKeyboard,
    PyperclipClipboard,
    RunState,
    make_window_title_checker,
)
from validation import ValidationError, parse_float

CONFIG_PATH = Path(__file__).with_name("config.json")
ORDERS = ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"]

# Match the uploaded Image-to-Model app's CustomTkinter appearance.
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")


def num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


class Vec3Entry:
    """A row of three entries."""

    def __init__(self, parent, row, label, on_return, width=8):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=2)
        self.vars = [tk.StringVar() for _ in range(3)]
        for i, var in enumerate(self.vars):
            entry = ttk.Entry(parent, textvariable=var, width=width)
            entry.grid(row=row, column=i + 1, padx=2, pady=2)
            entry.bind("<Return>", lambda _e: on_return())

    def get(self):
        return [v.get() for v in self.vars]

    def set(self, values):
        for var, value in zip(self.vars, values):
            var.set(num(value) if isinstance(value, float) else str(value))


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("3D Shape Builder - Studio Console Commands")
        self.geometry("1380x850")
        self.minsize(1100, 720)
        self.theme_var = tk.StringVar(master=self, value="Light")
        self._configure_widget_theme("Light")
        self._global_hotkey_module = None
        self._global_hotkey_handles = []
        try:
            config = AppConfig.load(CONFIG_PATH)
        except Exception as exc:  # corrupt config must not stop the app
            messagebox.showwarning("Config", f"Could not load config.json ({exc}). Using defaults.")
            config = AppConfig()
        self.model = Model(config)
        self.commands: list = []
        self.selected_uid = None
        self._loading = False
        self.executor = None
        self.worker = None
        self.events: "queue.Queue" = queue.Queue()
        self.report_callback_exception = self._on_callback_exception

        self._build_menu()
        self._build_layout()
        self.model.subscribe(self.on_model_changed)
        from terrain_tab import install_terrain_tab
        self.terrain_tab = install_terrain_tab(self)
        from procedural_tab import install_procedural_tab
        self.procedural_tab = install_procedural_tab(self)
        from save_command import install_save_command; install_save_command(self)
        self._load_global_fields()
        self._load_settings_fields()
        self.on_model_changed()
        self._install_global_hotkeys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_events)

    # ------------------------------------------------------------------ plumbing
    def _on_callback_exception(self, exc, val, tb):
        self.set_status(f"Error: {val}")

    def set_status(self, text: str) -> None:
        self.status.set(text)

    def guard(self, func):
        """Run a GUI action; show validation problems in the status bar instead of crashing."""

        def wrapped(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except (ValidationError, AutomationError, ValueError, KeyError) as exc:
                self.set_status(f"Error: {exc}")
                return None

        return wrapped

    # ------------------------------------------------------------------ theme
    def _configure_widget_theme(self, mode="Dark"):
        """Use the uploaded app's dark/blue CustomTkinter look for the ttk controls too."""
        dark = str(mode).casefold() != "light"
        self._theme_colours = {
            "bg": "#242424" if dark else "#f2f2f2",
            "surface": "#2b2b2b" if dark else "#ffffff",
            "field": "#343638" if dark else "#ffffff",
            "fg": "#f2f2f2" if dark else "#171717",
            "muted": "#b0b0b0" if dark else "#555555",
            "border": "#454545" if dark else "#c8c8c8",
            "accent": "#1f6aa5" if dark else "#3b8ed0",
            "select_fg": "#ffffff",
        }
        c = self._theme_colours
        try:
            style = ttk.Style(self)
            style.theme_use("clam")
            style.configure(".", background=c["bg"], foreground=c["fg"], fieldbackground=c["field"])
            style.configure("TFrame", background=c["bg"])
            style.configure("TLabelframe", background=c["bg"], foreground=c["fg"], bordercolor=c["border"])
            style.configure("TLabelframe.Label", background=c["bg"], foreground=c["fg"])
            style.configure("TLabel", background=c["bg"], foreground=c["fg"])
            style.configure("TButton", background=c["field"], foreground=c["fg"], bordercolor=c["border"], padding=(8, 5))
            style.map("TButton", background=[("active", c["accent"]), ("disabled", c["bg"])],
                      foreground=[("disabled", c["muted"]), ("active", c["select_fg"])])
            style.configure("Accent.TButton", background=c["accent"], foreground=c["select_fg"],
                            bordercolor=c["accent"], padding=(12, 7), font=("TkDefaultFont", 9, "bold"))
            style.map("Accent.TButton",
                      background=[("pressed", c["accent"]), ("active", c["accent"])],
                      foreground=[("disabled", c["muted"]), ("!disabled", c["select_fg"])])
            style.configure("TEntry", fieldbackground=c["field"], foreground=c["fg"], bordercolor=c["border"])
            style.configure("TCombobox", fieldbackground=c["field"], background=c["field"], foreground=c["fg"], arrowcolor=c["fg"])
            style.map("TCombobox", fieldbackground=[("readonly", c["field"])], foreground=[("readonly", c["fg"])])
            style.configure("TCheckbutton", background=c["bg"], foreground=c["fg"])
            style.map("TCheckbutton", background=[("active", c["bg"])])
            style.configure("TNotebook", background=c["bg"], borderwidth=0)
            style.configure("TNotebook.Tab", background=c["field"], foreground=c["fg"], padding=(10, 7))
            style.map("TNotebook.Tab", background=[("selected", c["accent"]), ("active", c["surface"])],
                      foreground=[("selected", c["select_fg"])])
            style.configure("Treeview", background=c["field"], fieldbackground=c["field"], foreground=c["fg"], rowheight=25)
            style.configure("Treeview.Heading", background=c["surface"], foreground=c["fg"], relief="flat")
            style.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", c["select_fg"])])
            style.configure("Vertical.TScrollbar", background=c["field"], troughcolor=c["bg"])
        except Exception:
            pass
        for pattern, value in (
            ("*Text.background", c["field"]),
            ("*Text.foreground", c["fg"]),
            ("*Text.insertBackground", c["fg"]),
            ("*Text.selectBackground", c["accent"]),
            ("*Text.selectForeground", c["select_fg"]),
            ("*Text.highlightBackground", c["border"]),
            ("*Menu.background", c["surface"]),
            ("*Menu.foreground", c["fg"]),
            ("*Menu.activeBackground", c["accent"]),
            ("*Menu.activeForeground", c["select_fg"]),
        ):
            self.option_add(pattern, value)
        self.configure(fg_color=c["bg"])
        self._recolour_text_widgets(self, c)

    def _recolour_text_widgets(self, widget, colours):
        for child in widget.winfo_children():
            if isinstance(child, tk.Text):
                child.configure(
                    bg=colours["field"], fg=colours["fg"],
                    insertbackground=colours["fg"],
                    selectbackground=colours["accent"],
                    selectforeground=colours["select_fg"],
                    highlightbackground=colours["border"],
                )
            self._recolour_text_widgets(child, colours)

    def change_theme(self, mode):
        ctk.set_appearance_mode(mode)
        self._configure_widget_theme(mode)
        if hasattr(self, "preview"):
            self.preview.set_theme(str(mode).casefold() != "light")
        if hasattr(self, "procedural_tab"):
            self.procedural_tab.set_theme(mode)
        self.set_status(f"Appearance: {mode}")

    # ------------------------------------------------------------------ menu
    def _build_menu(self):
        c = self._theme_colours
        bar = tk.Menu(self, bg=c["surface"], fg=c["fg"], activebackground=c["accent"],
                      activeforeground=c["select_fg"], borderwidth=0)
        file_menu = tk.Menu(bar, tearoff=0, bg=c["surface"], fg=c["fg"],
                            activebackground=c["accent"], activeforeground=c["select_fg"])
        file_menu.add_command(label="New model", command=self.new_model)
        file_menu.add_command(label="Open model...", command=self.open_model)
        file_menu.add_command(label="Save model...", command=self.save_model)
        file_menu.add_command(label="Import STL (wedge triangles)...", command=self.import_stl_dialog)
        file_menu.add_command(label="Import STL (voxels: shell or solid)...", command=self.import_stl_voxel_dialog)
        file_menu.add_command(label="Add test triangle (2 wedges)", command=self.guard(self.add_test_triangle))
        file_menu.add_separator()
        file_menu.add_command(label="Export commands...", command=self.export_commands)
        file_menu.add_command(label="Save settings (config.json)", command=self.save_settings_file)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.destroy)
        bar.add_cascade(label="File", menu=file_menu)
        view = tk.Menu(bar, tearoff=0, bg=c["surface"], fg=c["fg"],
                       activebackground=c["accent"], activeforeground=c["select_fg"])
        self.show_grid = tk.BooleanVar(value=True)
        self.show_bbox = tk.BooleanVar(value=True)
        view.add_checkbutton(label="Ground grid (XZ plane)", variable=self.show_grid, command=self._view_changed)
        view.add_checkbutton(label="Model bounding box", variable=self.show_bbox, command=self._view_changed)
        bar.add_cascade(label="View", menu=view)
        self.config(menu=bar)

    def _view_changed(self):
        self.preview.show_grid = self.show_grid.get()
        self.preview.show_bbox = self.show_bbox.get()
        self.preview.refresh()

    # ------------------------------------------------------------------ layout
    def _build_layout(self):
        self.status = tk.StringVar(value="Ready")

        # Header mirrors Image-to-Model: app title/help on the left and an appearance selector on the right.
        header = ctk.CTkFrame(self, corner_radius=0)
        header.pack(fill="x")
        header.grid_columnconfigure(0, weight=1)
        title_group = ctk.CTkFrame(header, fg_color="transparent")
        title_group.grid(row=0, column=0, sticky="w", padx=22, pady=12)
        ctk.CTkLabel(title_group, text="3D Shape Builder", font=("Segoe UI", 25, "bold")).pack(anchor="w")
        ctk.CTkLabel(title_group, text="F1 = Build   |   F2 = Stop", font=("Segoe UI", 12),
                     text_color=("gray35", "gray70")).pack(anchor="w", pady=(1, 0))
        self.theme_menu = ctk.CTkOptionMenu(
            header, values=["Dark", "Light", "System"], variable=self.theme_var,
            command=self.change_theme, width=120,
        )
        self.theme_menu.grid(row=0, column=1, sticky="e", padx=22, pady=14)

        body = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        body.pack(fill="both", expand=True, padx=14, pady=(4, 8))
        body.grid_columnconfigure(0, minsize=330)
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(2, minsize=480)
        body.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(body, width=330, corner_radius=12)
        centre = ctk.CTkFrame(body, corner_radius=12)
        right = ctk.CTkFrame(body, width=480, corner_radius=12)
        for fixed in (left, right):
            fixed.grid_propagate(False)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 7), pady=4)
        centre.grid(row=0, column=1, sticky="nsew", padx=7, pady=4)
        right.grid(row=0, column=2, sticky="nsew", padx=(7, 0), pady=4)

        self._build_list(left)
        self._build_dimension_panel(centre)
        self.preview = PreviewPanel(centre, self.model, on_select=self.on_preview_select)
        self.preview.set_theme(False)  # The application starts in light mode.
        self.preview.pack(fill="both", expand=True, padx=6, pady=6)

        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True, padx=6, pady=6)
        tabs = {}
        for name in ("Shape", "Model", "Commands", "Automation", "Settings"):
            tabs[name] = ttk.Frame(notebook, padding=6)
            notebook.add(tabs[name], text=name)
        self._build_shape_tab(tabs["Shape"])
        self._build_model_tab(tabs["Model"])
        self._build_commands_tab(tabs["Commands"])
        self._build_automation_tab(tabs["Automation"])
        self._build_settings_tab(tabs["Settings"])
        self._recolour_text_widgets(self, self._theme_colours)

        status_bar = ctk.CTkLabel(self, textvariable=self.status, anchor="w", height=25,
                                  fg_color=("gray90", "gray14"), corner_radius=6)
        status_bar.pack(side="bottom", fill="x", padx=14, pady=(0, 8))

    def _build_list(self, parent):
        ttk.Label(parent, text="Shapes").pack(anchor="w", padx=4, pady=(4, 0))
        cols = ("type", "size", "position")
        self.tree = ttk.Treeview(parent, columns=cols, show="tree headings", selectmode="browse", height=20)
        self.tree.heading("#0", text="Name")
        self.tree.heading("type", text="Type")
        self.tree.heading("size", text="Size")
        self.tree.heading("position", text="Position (centre)")
        self.tree.column("#0", width=95)
        self.tree.column("type", width=60)
        self.tree.column("size", width=80)
        self.tree.column("position", width=95)
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Button(row, text="Add cuboid", command=lambda: self.add_shape(CUBOID)).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Add wedge", command=lambda: self.add_shape(WEDGE)).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Add cylinder", command=lambda: self.add_shape(CYLINDER)).pack(side="left", expand=True, fill="x")
        row2 = ttk.Frame(parent)
        row2.pack(fill="x", padx=4, pady=(0, 6))
        ttk.Button(row2, text="Duplicate", command=self.guard(self.duplicate_shape)).pack(side="left", expand=True, fill="x")
        ttk.Button(row2, text="Delete", command=self.guard(self.delete_shape)).pack(side="left", expand=True, fill="x")

    def _build_dimension_panel(self, parent):
        box = ttk.LabelFrame(parent, text="Overall model (from transformed geometry)")
        box.pack(side="bottom", fill="x", padx=4, pady=4)
        self.dim_vars = {k: tk.StringVar(value="-") for k in ("size", "min", "max", "start", "anchor", "scale", "counts", "commands", "time")}
        labels = [
            ("size", "Width X / Height Y / Depth Z"),
            ("min", "World min (x, y, z)"),
            ("max", "World max (x, y, z)"),
            ("start", "Start coordinates"),
            ("anchor", "Original anchor (min corner, unrotated)"),
            ("scale", "Scale factor"),
            ("counts", "Cuboids / Wedges / Cylinders / Total"),
            ("commands", "Generated commands"),
            ("time", "Estimated typing time"),
        ]
        for r, (key, text) in enumerate(labels):
            ttk.Label(box, text=text).grid(row=r, column=0, sticky="w", padx=6)
            ttk.Label(box, textvariable=self.dim_vars[key], font=("TkFixedFont", 10)).grid(row=r, column=1, sticky="w", padx=6)

    def _build_shape_tab(self, tab):
        self.shape_title = tk.StringVar(value="No shape selected")
        ttk.Label(tab, textvariable=self.shape_title, font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=4, sticky="w")
        apply = self.guard(self.apply_shape_fields)
        ttk.Label(tab, text="").grid(row=1, column=0)
        for i, name in enumerate(("X / W", "Y / H", "Z / D")):
            ttk.Label(tab, text=name).grid(row=1, column=i + 1)
        self.f_size = Vec3Entry(tab, 2, "Size", apply)
        self.f_pos = Vec3Entry(tab, 3, "Position (bbox centre)", apply)
        self.f_rot = Vec3Entry(tab, 4, "Rotation rx ry rz (deg)", apply)
        self.f_col = Vec3Entry(tab, 5, "RGB (0-255)", apply)
        row = ttk.Frame(tab)
        row.grid(row=6, column=0, columnspan=4, pady=8, sticky="w")
        ttk.Button(row, text="Apply", command=apply).pack(side="left", padx=2)
        ttk.Button(row, text="Pick colour...", command=self.pick_colour).pack(side="left", padx=2)
        self.swatch = tk.Label(tab, text="      ", bg="#a3a2a5", relief="sunken")
        self.swatch.grid(row=6, column=3, sticky="e")
        ttk.Label(
            tab,
            wraplength=430,
            justify="left",
            text=(
                "Position is the centre of the shape's bounding box (cuboids and wedges), in model space. "
                "Exported coordinate = start + (position - model anchor) x scale; "
                "'Start = current anchor' on the Model tab makes exported values equal typed ones. "
                "Rotation is applied about that centre using the convention on the Settings tab. "
                "Press Enter in any box or click Apply. Wedges imported from a mesh keep an exact orientation: "
                "the rotation boxes then show the angles for the current convention, and typing different "
                "angles replaces that orientation."
            ),
        ).grid(row=7, column=0, columnspan=4, sticky="w", pady=6)

    def _build_model_tab(self, tab):
        apply = self.guard(self.apply_global_fields)
        ttk.Label(tab, text="World ID").grid(row=0, column=0, sticky="w")
        self.world_var = tk.StringVar()
        e = ttk.Entry(tab, textvariable=self.world_var, width=18)
        e.grid(row=0, column=1, columnspan=3, sticky="w", pady=2)
        e.bind("<Return>", lambda _e: apply())
        for i, name in enumerate(("X", "Y", "Z")):
            ttk.Label(tab, text=name).grid(row=1, column=i + 1)
        self.f_start = Vec3Entry(tab, 2, "Start coordinates", apply)
        ttk.Label(tab, text="Scale factor").grid(row=3, column=0, sticky="w")
        self.scale_var = tk.StringVar()
        e = ttk.Entry(tab, textvariable=self.scale_var, width=10)
        e.grid(row=3, column=1, sticky="w", pady=2)
        e.bind("<Return>", lambda _e: apply())
        ttk.Button(tab, text="Apply", command=apply).grid(row=4, column=0, pady=6, sticky="w")
        ttk.Button(tab, text="Start = current anchor", command=self.guard(self.start_from_anchor)).grid(row=4, column=1, columnspan=3, sticky="w")

        box = ttk.LabelFrame(tab, text="Resize to a target overall dimension (proportional)")
        box.grid(row=5, column=0, columnspan=4, sticky="ew", pady=8)
        self.target_axis = tk.StringVar(value="y")
        ttk.Combobox(box, textvariable=self.target_axis, values=["x", "y", "z"], width=3, state="readonly").grid(row=0, column=0, padx=4, pady=4)
        self.target_var = tk.StringVar()
        ttk.Entry(box, textvariable=self.target_var, width=10).grid(row=0, column=1, padx=4)
        ttk.Button(box, text="Set scale", command=self.guard(self.apply_target)).grid(row=0, column=2, padx=4)
        ttk.Label(
            tab,
            wraplength=430,
            justify="left",
            text=(
                "Anchor: the minimum corner of the model's UNROTATED local bounding box maps to the start "
                "coordinates. Rotated parts may extend slightly past it; see 'World min' under the preview.\n\n"
                "Scaling is proportional only: sizes and offsets from the anchor are multiplied by the scale; "
                "rotations, colours and the world ID are unchanged. Independent-axis scaling is not offered "
                "because it would shear rotated shapes, which the size command cannot express. Scaling is "
                "always recomputed from the original data."
            ),
        ).grid(row=6, column=0, columnspan=4, sticky="w")

    def _build_commands_tab(self, tab):
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Button(row, text="Generate / refresh", command=self.guard(self.generate)).pack(side="left", padx=2)
        ttk.Button(row, text="Copy all", command=self.guard(self.copy_all)).pack(side="left", padx=2)
        ttk.Button(row, text="Copy line", command=self.guard(self.copy_line)).pack(side="left", padx=2)
        ttk.Button(row, text="Export...", command=self.guard(self.export_commands)).pack(side="left", padx=2)
        ttk.Button(row, text="Clear", command=self.clear_commands).pack(side="left", padx=2)
        self.auto_refresh = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="Refresh automatically when the model changes", variable=self.auto_refresh).pack(anchor="w")
        frame = ttk.Frame(tab)
        frame.pack(fill="both", expand=True)
        self.cmd_text = tk.Text(frame, wrap="none", font=("TkFixedFont", 10), undo=False)
        ysb = ttk.Scrollbar(frame, orient="vertical", command=self.cmd_text.yview)
        xsb = ttk.Scrollbar(frame, orient="horizontal", command=self.cmd_text.xview)
        self.cmd_text.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        ysb.pack(side="right", fill="y")
        xsb.pack(side="bottom", fill="x")
        self.cmd_text.pack(fill="both", expand=True)
        ttk.Label(tab, text="'Copy line' copies the line under the text cursor (click a line first).").pack(anchor="w")

    def _build_automation_tab(self, tab):
        s = self.model.config.automation
        grid = ttk.Frame(tab)
        grid.pack(fill="x")
        self.a_vars = {}
        fields = [
            ("processing_wait", "Wait after Enter (s)", s.processing_wait),
            ("delay_between_commands", "Delay between commands (s)", s.delay_between_commands),
            ("processing_timeout", "Confirmation timeout (s)", s.processing_timeout),
            ("focus_countdown", "Focus countdown (s)", s.focus_countdown),
            ("paste_delay", "Delay after paste (s)", s.paste_delay),
            ("key_hold", "Key hold time (s)", s.key_hold),
            ("modifier_hold", "Ctrl hold before/after key (s)", s.modifier_hold),
            ("clip_settle", "Clipboard settle time (s)", s.clip_settle),
            ("paste_retries", "Paste retries per command (0-10)", s.paste_retries),
        ]
        for r, (key, label, default) in enumerate(fields):
            ttk.Label(grid, text=label).grid(row=r, column=0, sticky="w")
            self.a_vars[key] = tk.StringVar(value=str(default))
            ttk.Entry(grid, textvariable=self.a_vars[key], width=8).grid(row=r, column=1, sticky="w", pady=1)
        r = len(fields)
        ttk.Label(grid, text="Clear input between commands").grid(row=r, column=0, sticky="w")
        self.a_clear = tk.StringVar(value=s.clear_method)
        ttk.Combobox(grid, textvariable=self.a_clear, values=["none", "ctrl_a_delete", "backspace_count"], width=16, state="readonly").grid(row=r, column=1, sticky="w")
        self.a_safe = tk.BooleanVar(value=s.clear_confirmed_safe)
        ttk.Checkbutton(
            grid,
            text="I tested Ctrl+A / Delete: it only affects the console input",
            variable=self.a_safe,
        ).grid(row=r + 1, column=0, columnspan=2, sticky="w")
        ttk.Label(grid, text="Paste modifier").grid(row=r + 2, column=0, sticky="w")
        self.a_mod = tk.StringVar(value=s.paste_modifier)
        ttk.Combobox(grid, textvariable=self.a_mod, values=["ctrl", "command"], width=8, state="readonly").grid(row=r + 2, column=1, sticky="w")
        ttk.Label(grid, text="Console window title contains").grid(row=r + 3, column=0, sticky="w")
        self.a_title = tk.StringVar(value="")
        ttk.Entry(grid, textvariable=self.a_title, width=18).grid(row=r + 3, column=1, sticky="w")
        ttk.Label(grid, text="Keyboard backend").grid(row=r + 4, column=0, sticky="w")
        self.a_backend = tk.StringVar(value=s.input_backend)
        ttk.Combobox(grid, textvariable=self.a_backend,
                     values=["keyboard", "pydirectinput", "pyautogui"], width=16,
                     state="readonly").grid(row=r + 4, column=1, sticky="w")
        self.a_verify = tk.BooleanVar(value=s.verify_paste)
        ttk.Checkbutton(
            grid,
            text="Verify paste (slower): read console input back before Enter",
            variable=self.a_verify,
        ).grid(row=r + 5, column=0, columnspan=2, sticky="w")
        ttk.Label(
            tab, wraplength=430, justify="left",
            text=("Fast mode is the default and matches the uploaded Image-to-Model helper: copy one line, "
                  "Ctrl+A, Delete, Ctrl+V, Enter. Each command is submitted separately. Fast mode does not "
                  "read the console input back; enable Verify paste for the slower checked/retry workflow. "
                  "F1 starts and F2 stops the run, even while the game window is active."),
        ).pack(anchor="w", pady=(4, 6))

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=6)
        self.btn = {}
        for name, command in (
            ("Start", self.start_run),
            ("Pause", self.pause_run),
            ("Resume", self.resume_run),
            ("Cancel", self.cancel_run),
            ("Retry current", self.retry_current),
            ("Continue from next", self.continue_next),
        ):
            self.btn[name] = ttk.Button(row, text=name, command=self.guard(command))
            self.btn[name].pack(side="left", padx=1)
        self.est_var = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.est_var, font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.progress_var = tk.StringVar(value="Idle")
        self.current_var = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.progress_var).pack(anchor="w")
        ttk.Label(tab, textvariable=self.current_var, wraplength=430, font=("TkFixedFont", 9)).pack(anchor="w")
        self.log_text = tk.Text(tab, height=12, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.log_text.pack(fill="both", expand=True)
        ttk.Label(
            tab,
            wraplength=430,
            justify="left",
            text=(
                "Fast mode sends one line at a time using clipboard, Ctrl+A/Delete, Ctrl+V and Enter. "
                "It is not read back, so a dropped paste is not detected automatically. Enable Verify paste "
                "for the slower checked/retry workflow. With the default clear method, confirm Ctrl+A/Delete "
                "only affects the console input before running. Commands are reported as submitted, not "
                "confirmed, because console output is not currently read by the app. F1 starts; F2 stops."
            ),
        ).pack(anchor="w", pady=4)
        for var in (*self.a_vars.values(), self.a_clear, self.a_verify, self.a_safe, self.a_backend, self.a_mod):
            var.trace_add("write", self._update_estimate)
        self._update_buttons()

    def _build_settings_tab(self, tab):
        cfg = self.model.config
        grid = ttk.Frame(tab)
        grid.pack(fill="x")
        ttk.Label(grid, text="Rotation order (applied first to last)").grid(row=0, column=0, sticky="w")
        self.s_order = tk.StringVar()
        ttk.Combobox(grid, textvariable=self.s_order, values=ORDERS, width=6, state="readonly").grid(row=0, column=1, sticky="w")
        ttk.Label(grid, text="Rotation frame").grid(row=1, column=0, sticky="w")
        self.s_frame = tk.StringVar()
        ttk.Combobox(grid, textvariable=self.s_frame, values=["extrinsic", "intrinsic"], width=10, state="readonly").grid(row=1, column=1, sticky="w")
        ttk.Label(grid, text="Flip axis direction (rx, ry, rz)").grid(row=2, column=0, sticky="w")
        self.s_flip = [tk.BooleanVar() for _ in range(3)]
        flips = ttk.Frame(grid)
        flips.grid(row=2, column=1, sticky="w")
        for name, var in zip(("rx", "ry", "rz"), self.s_flip):
            ttk.Checkbutton(flips, text=name, variable=var).pack(side="left")
        self.s_norm = tk.BooleanVar()
        ttk.Checkbutton(grid, text="Export canonical Euler angles recomputed from the orientation", variable=self.s_norm).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(grid, text="Wedge vertical face on").grid(row=4, column=0, sticky="w")
        self.s_wedge = tk.StringVar()
        ttk.Combobox(grid, textvariable=self.s_wedge, values=["+x", "-x", "+z", "-z"], width=6, state="readonly").grid(row=4, column=1, sticky="w")
        ttk.Label(grid, text="Colour export").grid(row=5, column=0, sticky="w")
        self.s_color = tk.StringVar()
        ttk.Combobox(grid, textvariable=self.s_color, values=["int255", "float01"], width=8, state="readonly").grid(row=5, column=1, sticky="w")
        ttk.Label(grid, text="Cylinder round faces point along").grid(row=6, column=0, sticky="w")
        self.s_cyl = tk.StringVar()
        ttk.Combobox(grid, textvariable=self.s_cyl, values=["x", "y", "z"], width=6, state="readonly").grid(row=6, column=1, sticky="w")
        ttk.Button(grid, text="Apply settings", command=self.guard(self.apply_settings)).grid(row=7, column=0, pady=6, sticky="w")
        ttk.Label(tab, text="Unverified assumptions (not tested against the real console):", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 2))
        box = tk.Text(tab, wrap="word", height=14, font=("TkDefaultFont", 9))
        box.insert("1.0", "\n\n".join(f"{i + 1}. {a}" for i, a in enumerate(UNVERIFIED_ASSUMPTIONS)))
        box.configure(state="disabled")
        box.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ field <-> model
    def _load_global_fields(self):
        self.world_var.set(self.model.world_id)
        self.f_start.set(list(self.model.start))
        self.scale_var.set(num(self.model.scale))

    def _load_settings_fields(self):
        cfg = self.model.config
        self.s_order.set(cfg.rotation.order)
        self.s_frame.set(cfg.rotation.frame)
        for var, sign in zip(self.s_flip, cfg.rotation.axis_signs):
            var.set(sign == -1)
        self.s_norm.set(cfg.rotation.normalize_export)
        self.s_wedge.set(cfg.wedge.high_side)
        self.s_color.set(cfg.console.color_format)
        self.s_cyl.set(cfg.cylinder.axis)

    def apply_settings(self):
        cfg = self.model.config
        cfg.rotation.order = self.s_order.get()
        cfg.rotation.frame = self.s_frame.get()
        cfg.rotation.axis_signs = tuple(-1 if v.get() else 1 for v in self.s_flip)
        cfg.rotation.normalize_export = self.s_norm.get()
        cfg.wedge.high_side = self.s_wedge.get()
        cfg.console.color_format = self.s_color.get()
        cfg.cylinder.axis = self.s_cyl.get()
        cfg.validate()
        self.on_model_changed()
        self.set_status("Settings applied (use File > Save settings to keep them)")

    def save_settings_file(self):
        self.model.config.save(CONFIG_PATH)
        self.set_status(f"Settings saved to {CONFIG_PATH}")

    def apply_global_fields(self):
        # validate everything first so a bad value changes nothing
        from validation import parse_vec3, validate_scale, validate_world_id

        world = validate_world_id(self.world_var.get(), self.model.config.console.world_id_pattern)
        start = parse_vec3(self.f_start.get(), "start")
        scale = validate_scale(self.scale_var.get())
        self.model._world_id, self.model._start, self.model._scale = world, start, scale
        self.model._changed()
        self.set_status("Global settings applied")

    def start_from_anchor(self):
        self.model.set_start_from_current_anchor()
        self._load_global_fields()

    def apply_target(self):
        k = scale_for_target(self.model, self.target_axis.get(), self.target_var.get())
        self.model.scale = k
        self._load_global_fields()
        self.set_status(f"Scale set to {num(k)}")

    # ------------------------------------------------------------------ shapes
    def add_shape(self, kind):
        offset = 5.0 * self.model.count()
        shape = self.model.add(kind, size=(4.0, 4.0, 4.0), position=(offset, 2.0, 0.0),
                               color={CUBOID: (163, 162, 165), WEDGE: (196, 100, 60), CYLINDER: (90, 140, 200)}[kind])
        self.select_uid(shape.uid)

    def duplicate_shape(self):
        if self.selected_uid is None:
            raise ValidationError("select a shape first")
        self.select_uid(self.model.duplicate(self.selected_uid).uid)

    def delete_shape(self):
        if self.selected_uid is None:
            raise ValidationError("select a shape first")
        self.model.remove(self.selected_uid)
        self.selected_uid = None
        self.on_model_changed()

    def apply_shape_fields(self):
        if self.selected_uid is None:
            raise ValidationError("select a shape first")
        self.model.update(
            self.selected_uid,
            size=self.f_size.get(),
            position=self.f_pos.get(),
            rotation=self.f_rot.get(),
            color=self.f_col.get(),
        )
        self.set_status("Shape updated")

    def pick_colour(self):
        if self.selected_uid is None:
            return
        _rgb, hexcode = colorchooser.askcolor(color=self.swatch.cget("bg"))
        if hexcode:
            rgb = [int(hexcode[i:i + 2], 16) for i in (1, 3, 5)]
            self.f_col.set(rgb)
            self.guard(self.apply_shape_fields)()

    def select_uid(self, uid):
        self.selected_uid = uid
        if uid is not None and self.tree.exists(str(uid)):
            self.tree.selection_set(str(uid))
            self.tree.see(str(uid))
        elif uid is None:
            self.tree.selection_remove(self.tree.selection())
        self._load_shape_fields()
        self.preview.select(uid)

    def on_tree_select(self, _event):
        if self._loading:
            return
        sel = self.tree.selection()
        self.selected_uid = int(sel[0]) if sel else None
        self._load_shape_fields()
        self.preview.select(self.selected_uid)

    def on_preview_select(self, uid):
        self.select_uid(uid)

    def _load_shape_fields(self):
        if self.selected_uid is None:
            self.shape_title.set("No shape selected")
            for f in (self.f_size, self.f_pos, self.f_rot, self.f_col):
                f.set(["", "", ""])
            return
        shape = self.model.get(self.selected_uid)
        self.shape_title.set(shape.label + ("  (exact orientation from import)" if shape.orientation is not None else ""))
        self.f_size.set(list(shape.size))
        self.f_pos.set(list(shape.position))
        self.f_rot.set(list(self.model.effective_rotation(shape)))
        self.f_col.set(list(shape.color))
        self.swatch.configure(bg="#%02x%02x%02x" % shape.color)

    # ------------------------------------------------------------------ refresh
    def on_model_changed(self):
        self._loading = True
        try:
            self.tree.delete(*self.tree.get_children())
            for s in self.model.shapes:
                self.tree.insert(
                    "", "end", iid=str(s.uid), text=s.label,
                    values=(s.kind, " x ".join(num(v) for v in s.size), ", ".join(num(v) for v in s.position)),
                )
            if self.selected_uid is not None and not any(s.uid == self.selected_uid for s in self.model.shapes):
                self.selected_uid = None
            if self.selected_uid is not None:
                self.tree.selection_set(str(self.selected_uid))
        finally:
            self._loading = False
        if self.selected_uid is not None:
            self._load_shape_fields()
        else:
            self._load_shape_fields()
        self.preview.selected_uid = self.selected_uid
        self.preview.refresh()
        if self.auto_refresh.get():
            self._safe_generate()
        self._update_dimensions()

    def _safe_generate(self):
        try:
            self.commands = generate_commands(self.model)
            self._show_commands()
        except ValidationError as exc:
            self.commands = []
            self._show_commands()
            self.set_status(f"Cannot generate commands: {exc}")

    def _show_commands(self):
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("1.0", "\n".join(self.commands))
        self.cmd_text.configure(state="normal")

    def _update_dimensions(self):
        d = compute_dimensions(self.model)
        fmt = lambda t: "(" + ", ".join(f"{v:.3f}" for v in t) + ")"
        self.dim_vars["size"].set(f"{d.size[0]:.3f} / {d.size[1]:.3f} / {d.size[2]:.3f}")
        self.dim_vars["min"].set(fmt(d.minimum))
        self.dim_vars["max"].set(fmt(d.maximum))
        self.dim_vars["start"].set(fmt(d.start))
        self.dim_vars["anchor"].set(fmt(d.anchor))
        self.dim_vars["scale"].set(f"{d.scale:.6g}")
        self.dim_vars["counts"].set(f"{d.cuboids} / {d.wedges} / {d.cylinders} / {d.total}")
        self.dim_vars["commands"].set(str(len(self.commands)))
        self._update_estimate()

    # ------------------------------------------------------------------ commands
    def generate(self):
        self.commands = generate_commands(self.model)
        self._show_commands()
        self._update_dimensions()
        self.set_status(f"Generated {len(self.commands)} commands")

    def clear_commands(self):
        self.commands = []
        self.auto_refresh.set(False)
        self._show_commands()
        self._update_dimensions()
        self.set_status("Command list cleared (auto-refresh turned off)")

    FINAL_COMMAND = ""  # no automatic world-save command; configured optionally in Settings

    def _run_commands(self):
        """Return generated commands only unless an optional save command is configured."""
        return self._current_commands()

    def _current_commands(self):
        text = self.cmd_text.get("1.0", "end")
        lines = [ln.strip() for ln in text.splitlines()]
        return [ln for ln in lines if ln]

    def copy_all(self):
        text = commands_to_text(self._current_commands())
        self.clipboard_clear()
        self.clipboard_append(text)
        self.set_status(f"Copied {len(self._current_commands())} commands")

    def copy_line(self):
        index = self.cmd_text.index("insert").split(".")[0]
        line = self.cmd_text.get(f"{index}.0", f"{index}.end").strip()
        if not line:
            raise ValidationError("the cursor is on an empty line")
        self.clipboard_clear()
        self.clipboard_append(line)
        self.set_status(f"Copied: {line}")

    def export_commands(self):
        commands = self._current_commands()
        if not commands:
            raise ValidationError("no commands to export; generate them first")
        text = commands_to_text(commands)
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if path:
            Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")
            self.set_status(f"Exported {len(commands)} commands to {path}")

    # ------------------------------------------------------------------ files
    def new_model(self):
        if self.model.shapes and not messagebox.askyesno("New model", "Discard the current model?"):
            return
        self.selected_uid = None
        self.model.clear()

    def open_model(self):
        path = filedialog.askopenfilename(filetypes=[("Model JSON", "*.json")])
        if not path:
            return
        try:
            self.model.load_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, ValidationError) as exc:
            messagebox.showerror("Open model", str(exc))
            return
        self.selected_uid = None
        self._load_global_fields()
        self.on_model_changed()

    def save_model(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Model JSON", "*.json")])
        if path:
            Path(path).write_text(json.dumps(self.model.to_dict(), indent=2), encoding="utf-8")
            self.set_status(f"Saved {path}")

    # ------------------------------------------------------------------ STL import
    @staticmethod
    def _wedge_specs(parts):
        return [
            dict(kind=w.kind, size=w.size, position=w.position, orientation=w.orientation, color=(163, 162, 165))
            for w in parts
        ]

    def add_test_triangle(self):
        """One triangle made of 2 wedges: a quick way to check the wedge orientation in the game."""
        high_side = self.model.config.wedge.high_side
        wedges = triangle_to_wedges((0, 0, 0), (12, 0, 0), (4, 9, 3), 0.2, high_side, single_for_right=False)
        self.selected_uid = None
        self.model.add_many(None, self._wedge_specs(shift_to_origin(wedges)))
        self.set_status("Added a test triangle: 2 wedges, corners (0,0,0) (12,0,0) (4,9,3) relative to each other")

    @staticmethod
    def _add_reduction_rows(body, row, default_target):
        """Two entry rows for the triangle reduction; returns their StringVars."""
        target, error = tk.StringVar(value=str(default_target)), tk.StringVar(value="0")
        ttk.Label(body, text="Reduce to N triangles (0 = off)").grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(body, textvariable=target, width=8).grid(row=row, column=1, sticky="w")
        ttk.Label(body, text="Max error, % of size (0 = none)").grid(row=row + 1, column=0, sticky="w", pady=2)
        ttk.Entry(body, textvariable=error, width=8).grid(row=row + 1, column=1, sticky="w")
        return target, error

    @staticmethod
    def _read_reduction(target, error):
        """(reduce_to or None, max_error fraction or None) from the two entries."""
        return parse_reduction_inputs(target.get(), error.get())

    def import_stl_dialog(self):
        """Import an STL: boxes -> cuboids, cylinders -> cylinders, flat rectangles -> slabs, the rest -> wedges."""
        path = filedialog.askopenfilename(filetypes=[("STL mesh", "*.stl"), ("All files", "*.*")])
        if not path:
            return
        try:
            tris = parse_stl(path)
        except ValidationError as exc:
            messagebox.showerror("Import STL", str(exc))
            return
        high_side = self.model.config.wedge.high_side
        dlg = tk.Toplevel(self)
        dlg.title("Import STL as cuboids, cylinders and wedges")
        dlg.transient(self)
        dlg.grab_set()
        body = ttk.Frame(dlg, padding=10)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"{Path(path).name}: {len(tris)} triangles", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        size, thick, cap = tk.StringVar(value="40"), tk.StringVar(value="0.2"), tk.StringVar(value="300")
        up, mode = tk.StringVar(value="z"), tk.StringVar(value="append")
        single = tk.BooleanVar(value=True)
        detect = tk.BooleanVar(value=True)
        min_sides = tk.StringVar(value="12")
        sink = tk.BooleanVar(value=True)
        rows = [
            ("Longest side in model units", size),
            ("Face thickness (model units)", thick),
            ("Part cap (4 commands per part)", cap),
        ]
        for r, (label, var) in enumerate(rows, start=1):
            ttk.Label(body, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(body, textvariable=var, width=8).grid(row=r, column=1, sticky="w")
        reduce_var, error_var = self._add_reduction_rows(body, 4, 150)
        ttk.Label(body, text="Mesh up axis").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Combobox(body, textvariable=up, values=["z", "y"], width=4, state="readonly").grid(row=6, column=1, sticky="w")
        ttk.Label(body, text="Existing shapes").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Combobox(body, textvariable=mode, values=["append", "replace"], width=8, state="readonly").grid(row=7, column=1, sticky="w")
        ttk.Checkbutton(body, text="One wedge for right-angled triangles", variable=single).grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(body, text="Detect boxes, cylinders and rectangles (far fewer parts)", variable=detect).grid(row=9, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="Smallest cylinder (number of sides)").grid(row=10, column=0, sticky="w", pady=2)
        ttk.Entry(body, textvariable=min_sides, width=8).grid(row=10, column=1, sticky="w")
        ttk.Checkbutton(
            body, text="Sink faces into the model (outer face flush, edges overlap inside)", variable=sink
        ).grid(row=11, column=0, columnspan=2, sticky="w")
        ttk.Label(
            body,
            wraplength=380,
            justify="left",
            text=(
                "Detect: a closed box becomes ONE cuboid, a closed cylinder (round faces square to the sides) "
                f"ONE cylinder (axis along {self.model.config.cylinder.axis.upper()} when unrotated, see Settings), a flat rectangle one "
                "thin cuboid. Cylinders are used at the fitted radius whatever their triangle count. Any other flat "
                "face is redrawn from its outline with the fewest triangles. Only complete, clean solids are converted. "
                "Reduce (below) then applies to the leftover triangles only. "
                "Reduce: the mesh is simplified first (flat areas merge, curved ones keep detail; open "
                "outlines stay in place). Every triangle costs 1-2 wedges = 4-8 commands, so about half the "
                "wedge cap fits. A mesh already below the number is left alone; 'max error' stops reducing "
                "when the surface would deviate more than that share of the longest side. "
                "Each triangle is rebuilt from 2 right-angled wedges (no voxels); faces become slabs of the "
                f"given thickness. The wedge shape assumed is 'vertical face on {high_side}' (Settings tab): "
                "choose it BEFORE importing, it cannot be changed afterwards. Wedge orientations are stored "
                "exactly and turned into angles only when commands are generated, using the rotation "
                "convention on the Settings tab. Most CAD/slicer STL files are Z-up; pick 'y' if yours is "
                "already Y-up. The model anchor (minimum corner of the unrotated wedge boxes) is placed at the origin; "
                "the visible surface starts slightly inside it, see 'World min' under the preview."
            ),
        ).grid(row=12, column=0, columnspan=2, sticky="w", pady=6)
        bar = ttk.Progressbar(body, maximum=1.0, length=300)
        bar.grid(row=13, column=0, columnspan=2, sticky="ew")
        message = tk.StringVar()
        ttk.Label(body, textvariable=message, wraplength=380, foreground="#a00000").grid(row=14, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(body)
        buttons.grid(row=15, column=0, columnspan=2, pady=6, sticky="e")

        def run():
            message.set("")
            try:
                reduce_to, max_error = self._read_reduction(reduce_var, error_var)
                result = import_triangles(
                    path,
                    reduce_to=reduce_to,
                    max_error=max_error,
                    target_size=parse_float(size.get(), "longest side"),
                    up_axis=up.get(),
                    thickness=parse_float(thick.get(), "thickness"),
                    high_side=high_side,
                    max_parts=int(parse_float(cap.get(), "part cap")),
                    recognize=detect.get(),
                    inset=sink.get(),
                    min_cylinder_facets=int(parse_float(min_sides.get(), "smallest cylinder")),
                    cylinder_axis=self.model.config.cylinder.axis,
                    single_wedge_for_right_triangles=single.get(),
                    triangles=tris,
                    progress=lambda f: (bar.configure(value=f), dlg.update()),
                )
                self.selected_uid = None
                self.model.add_many(None, self._wedge_specs(result.parts), replace=(mode.get() == "replace"))
            except (ValidationError, ValueError) as exc:
                message.set(str(exc))
                return
            n_commands = len(result.parts) * 4
            self.set_status(
                f"Imported {len(result.parts)} parts from {Path(path).name}: {result.boxes} boxes, "
                f"{result.cylinders} cylinders, {result.slabs} rectangles, {result.wedges} wedges = {n_commands} "
                f"commands, about {self._estimate_for(n_commands)} to type. " + " ".join(result.notes)
            )
            dlg.destroy()

        ttk.Button(buttons, text="Import", command=run).pack(side="left", padx=2)
        ttk.Button(buttons, text="Cancel", command=dlg.destroy).pack(side="left", padx=2)

    def import_stl_voxel_dialog(self):
        path = filedialog.askopenfilename(filetypes=[("STL mesh", "*.stl"), ("All files", "*.*")])
        if not path:
            return
        try:
            tris = parse_stl(path)
        except ValidationError as exc:
            messagebox.showerror("Import STL", str(exc))
            return
        dlg = tk.Toplevel(self)
        dlg.title("Import STL as voxels")
        dlg.transient(self)
        dlg.grab_set()
        body = ttk.Frame(dlg, padding=10)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"{Path(path).name}: {len(tris)} triangles", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        div, size, cap = tk.StringVar(value="24"), tk.StringVar(value="40"), tk.StringVar(value="300")
        up, mode = tk.StringVar(value="z"), tk.StringVar(value="append")
        fill = tk.StringVar(value="shell (triangles)")
        rows = [
            (f"Voxels along longest side (1-{MAX_DIVISIONS})", div),
            ("Longest side in model units", size),
            ("Part cap (4 commands per part)", cap),
        ]
        for r, (label, var) in enumerate(rows, start=1):
            ttk.Label(body, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(body, textvariable=var, width=8).grid(row=r, column=1, sticky="w")
        reduce_var, error_var = self._add_reduction_rows(body, 4, 0)
        ttk.Label(body, text="Mesh up axis").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Combobox(body, textvariable=up, values=["z", "y"], width=4, state="readonly").grid(row=6, column=1, sticky="w")
        ttk.Label(body, text="Existing shapes").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Combobox(body, textvariable=mode, values=["append", "replace"], width=8, state="readonly").grid(row=7, column=1, sticky="w")
        ttk.Label(body, text="Fill").grid(row=8, column=0, sticky="w", pady=2)
        ttk.Combobox(body, textvariable=fill, values=["shell (triangles)", "solid"], width=16, state="readonly").grid(row=8, column=1, sticky="w")
        ttk.Label(
            body,
            wraplength=360,
            justify="left",
            text=(
                "Reduce simplifies the mesh before voxelising; it mainly speeds up the shell on big meshes "
                "and smooths tiny detail (the part count depends on the voxel grid, not on the triangles). "
                "Voxels are merged into cuboids (a staircase approximation; no wedges). "
                "'shell (triangles)' voxelises the triangles themselves: a hollow surface that also works on "
                "open meshes and single triangles. A thin shell merges into cuboids less well than a solid, so "
                "it can need MORE parts than 'solid' even though it has fewer voxels; check the part cap. "
                "Voxels that a triangle only touches are included, so the shell has no gaps. 'solid' fills the "
                "inside and needs a closed mesh. Most CAD/slicer STL files are Z-up; pick 'y' if yours is "
                "already Y-up. "
                "The result is placed with its minimum corner at the model origin."
            ),
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=6)
        bar = ttk.Progressbar(body, maximum=1.0, length=300)
        bar.grid(row=10, column=0, columnspan=2, sticky="ew")
        message = tk.StringVar()
        ttk.Label(body, textvariable=message, wraplength=360, foreground="#a00000").grid(row=11, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(body)
        buttons.grid(row=12, column=0, columnspan=2, pady=6, sticky="e")

        def run():
            message.set("")
            try:
                reduce_to, max_error = self._read_reduction(reduce_var, error_var)
                result = import_stl(
                    path,
                    reduce_to=reduce_to,
                    max_error=max_error,
                    divisions=int(parse_float(div.get(), "voxels")),
                    target_size=parse_float(size.get(), "longest side"),
                    up_axis=up.get(),
                    max_parts=int(parse_float(cap.get(), "part cap")),
                    triangles=tris,
                    surface_only=fill.get().startswith("shell"),
                    progress=lambda f: (bar.configure(value=f), dlg.update()),
                )
                specs = [dict(size=sz, position=pos, color=(163, 162, 165)) for sz, pos in result.parts]
                self.selected_uid = None
                self.model.add_many(CUBOID, specs, replace=(mode.get() == "replace"))
            except (ValidationError, ValueError) as exc:
                message.set(str(exc))
                return
            self.set_status(
                f"Imported {len(result.parts)} cuboids ({len(result.parts) * 4} commands) from {Path(path).name}. "
                + " ".join(result.notes)
            )
            dlg.destroy()

        ttk.Button(buttons, text="Import", command=run).pack(side="left", padx=2)
        ttk.Button(buttons, text="Cancel", command=dlg.destroy).pack(side="left", padx=2)

    # ------------------------------------------------------------------ global hotkeys (copied workflow from Image-to-Model)
    def _install_global_hotkeys(self):
        try:
            import keyboard as keyboard_hooks
            self._global_hotkey_module = keyboard_hooks
            self._global_hotkey_handles = [
                keyboard_hooks.add_hotkey("f1", lambda: self._dispatch_hotkey(self.guard(self.start_run))),
                keyboard_hooks.add_hotkey("f2", lambda: self._dispatch_hotkey(self.cancel_run)),
            ]
        except Exception as exc:
            self._global_hotkey_module = None
            self._global_hotkey_handles = []
            self.set_status(f"Global F1/F2 hotkeys unavailable: {exc}")

    def _dispatch_hotkey(self, callback):
        try:
            self.after(0, callback)
        except tk.TclError:
            pass

    def _on_close(self):
        try:
            if self.executor is not None:
                self.executor.cancel()
            if self._global_hotkey_module is not None:
                for handle in self._global_hotkey_handles:
                    try:
                        self._global_hotkey_module.remove_hotkey(handle)
                    except Exception:
                        pass
        finally:
            self.destroy()

    # ------------------------------------------------------------------ automation
    def _automation_from_fields(self):
        """Settings parsed from the Automation tab into a COPY (nothing in the config changes)."""
        s = dataclasses.replace(self.model.config.automation)
        for key in (
            "processing_wait", "delay_between_commands", "processing_timeout",
            "paste_delay", "key_hold", "modifier_hold", "clip_settle",
        ):
            setattr(s, key, parse_float(self.a_vars[key].get(), key))
        for key in ("focus_countdown", "paste_retries"):
            value = parse_float(self.a_vars[key].get(), key)
            if value != int(value):
                raise ValidationError(f"{key}: must be a whole number")
            setattr(s, key, int(value))
        s.clear_method = self.a_clear.get()
        s.clear_confirmed_safe = self.a_safe.get()
        s.paste_modifier = self.a_mod.get()
        s.verify_paste = self.a_verify.get()
        s.input_backend = self.a_backend.get()
        return s

    def _read_automation_settings(self):
        s = self._automation_from_fields()
        self.model.config.automation = s
        return s

    def _update_estimate(self, *_args):
        """Show how long typing the commands will take with the settings currently on the tab."""
        var = getattr(self, "est_var", None)
        if var is None or not hasattr(self, "cmd_text"):
            return
        try:
            commands = self._run_commands()
            if not commands:
                text = "no commands yet"
            else:
                seconds = estimate_run_seconds(commands, self._automation_from_fields())
                text = f"about {format_duration(seconds)} for {len(commands)} commands"
        except (ValidationError, ValueError):
            text = "fix the automation fields to see an estimate"
        var.set(text)
        self.dim_vars["time"].set(text)

    def _estimate_for(self, command_count):
        try:
            return format_duration(estimate_run_seconds(["x"] * command_count, self._automation_from_fields()))
        except (ValidationError, ValueError):
            return "?"

    def start_run(self):
        if self.worker and self.worker.is_alive():
            raise AutomationError("a run is already in progress")
        commands = self._run_commands()
        if not commands:
            raise ValidationError("no commands to run; generate them first")
        settings = self._read_automation_settings()
        try:
            clipboard = PyperclipClipboard()
            if settings.input_backend == "keyboard":
                keyboard = KeyboardLibraryKeyboard(settings.modifier_hold)
            elif settings.input_backend == "pydirectinput":
                keyboard = PyDirectInputKeyboard(settings.key_hold, settings.modifier_hold)
            else:
                keyboard = PyAutoGUIKeyboard(settings.key_hold, settings.modifier_hold)
        except AutomationUnavailable as exc:
            messagebox.showerror("Automation unavailable", f"{exc}\n\nExport the commands to a file instead.")
            return
        title = self.a_title.get().strip()
        checker = make_window_title_checker(title) if title else None
        self.executor = Executor(
            commands, settings, keyboard, clipboard,
            focus_checker=checker,
            on_log=lambda m: self.events.put(("log", m)),
            on_progress=lambda ex: self.events.put(("progress", None)),
        )
        paste_mode = (
            "FAST direct paste (clipboard -> Ctrl+A/Delete -> Ctrl+V -> Enter); input is not read back."
            if not settings.verify_paste else
            "VERIFIED paste (clipboard -> paste -> read input back -> Enter, with retries)."
        )
        if not messagebox.askokcancel(
            "Start automation",
            f"{len(commands)} commands will be pasted one at a time.\n\n{paste_mode}\n\n"
            f"After OK you have {settings.focus_countdown} s to click the console INPUT field.\n"
            "Do not touch keyboard or mouse while it runs. F2 stops the run. Move the mouse to a screen corner to abort.",
        ):
            self.executor = None
            return
        self._clear_log()
        self._spawn(lambda: self.executor.start(lambda n: self.events.put(("log", f"focus the console... {n}"))))

    def _spawn(self, target):
        def run():
            try:
                target()
            except Exception as exc:  # keep the thread from dying silently
                self.events.put(("log", f"unexpected error: {exc}"))
            self.events.put(("progress", None))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def pause_run(self):
        if self.executor:
            self.executor.pause()

    def resume_run(self):
        if not self.executor or self.executor.state != RunState.PAUSED:
            raise AutomationError("nothing to resume")
        self.set_status("Click the console input; resuming in a moment")
        self._spawn(self.executor.resume)

    def cancel_run(self):
        if self.executor:
            self.executor.cancel()

    def retry_current(self):
        if self.executor:
            self.executor.retry_current()

    def continue_next(self):
        if self.executor:
            self.executor.continue_from_next()

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.log_text.configure(state="normal")
                    self.log_text.insert("end", payload + "\n")
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        ex = self.executor
        if ex:
            done = sum(1 for r in ex.records if r.status.value in ("submitted", "confirmed"))
            self.progress_var.set(
                f"{ex.state.value.upper()}  |  command {min(ex.index + 1, ex.total)}/{ex.total}  |  "
                f"submitted/confirmed: {done}  |  {ex.summary()}"
            )
            self.current_var.set(f"Current: {ex.current_text}" + (f"\nLast error: {ex.last_error}" if ex.last_error else ""))
        self._update_buttons()
        self.after(150, self._poll_events)

    def _update_buttons(self):
        ex = self.executor
        state = ex.state if ex else None
        running = bool(self.worker and self.worker.is_alive())
        enabled = {
            "Start": not running and state in (None, RunState.COMPLETE, RunState.CANCELLED),
            "Pause": running and state == RunState.RUNNING,
            "Resume": not running and state == RunState.PAUSED,
            "Cancel": ex is not None and state in (RunState.RUNNING, RunState.PAUSED, RunState.ERROR),
            "Retry current": not running and state == RunState.ERROR,
            "Continue from next": not running and state == RunState.ERROR,
        }
        for name, on in enabled.items():
            self.btn[name].state(["!disabled"] if on else ["disabled"])


def main() -> int:
    app = App()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
