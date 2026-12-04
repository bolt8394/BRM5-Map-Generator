"""Optional save-world command appended after generated model commands.

The field is shown on the Settings tab. It is deliberately EMPTY by default so the
application never silently saves over a named world. The value is remembered in
``save_command.json`` next to this file. Leave it blank to disable the final command.
"""
from __future__ import annotations

import json
import os
from typing import List, Sequence

try:
    import tkinter as tk
    from tkinter import ttk
except Exception:  # pragma: no cover
    tk = ttk = None  # type: ignore

DEFAULT = ""
LEGACY_DEFAULTS = {"file save art"}
STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "save_command.json")


def clean(text) -> str:
    """One console line: newlines/tabs become spaces, ends trimmed."""
    return " ".join(str(text or "").split())


def with_final(commands: Sequence[str], text) -> List[str]:
    """The macro list: the shape commands, then the final command (nothing added when empty or no commands)."""
    commands = list(commands)
    final = clean(text)
    return commands + [final] if commands and final else commands


def load(path: str = STORE) -> str:
    """Load the optional command, migrating the old unsafe built-in default to blank."""
    try:
        with open(path, encoding="utf-8") as fh:
            value = clean(json.load(fh).get("final_command", ""))
    except (OSError, ValueError, TypeError, AttributeError):
        # Fail closed: a missing or damaged preference must never trigger a world save.
        return DEFAULT
    if value.casefold() in LEGACY_DEFAULTS:
        return DEFAULT
    return value


def save(text, path: str = STORE) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"final_command": clean(text)}, fh)
        return True
    except Exception:
        return False


def _settings_tab(app):
    """Find the Settings tab in the app's main notebook."""
    def find(widget):
        for child in widget.winfo_children():
            if isinstance(child, ttk.Notebook):
                return child
            hit = find(child)
            if hit is not None:
                return hit
        return None

    notebook = find(app)
    if notebook is None:
        return None
    for tab_id in notebook.tabs():
        if str(notebook.tab(tab_id, "text")).strip().casefold() == "settings":
            return notebook.nametowidget(tab_id)
    return None


def install_save_command(app, path: str = STORE) -> "tk.StringVar":
    """Add the optional save-world command field to Settings and wire it into runs."""
    var = tk.StringVar(value=load(path))
    tab = _settings_tab(app)
    if tab is None:
        # Do not silently put the field in another tab: the user expects it in Settings.
        raise RuntimeError("Could not find the Settings tab for the save-world command field")

    box = ttk.LabelFrame(
        tab,
        text="Save-world command (optional; runs after generated commands; leave blank to skip)",
        padding=6,
    )
    children = tab.pack_slaves()
    # Insert just below the settings controls and above the explanatory assumptions panel.
    if len(children) >= 2:
        box.pack(fill="x", pady=6, before=children[1])
    else:
        box.pack(fill="x", pady=6)

    entry = ttk.Entry(box, textvariable=var, width=44)
    entry.pack(fill="x", expand=True)
    var.trace_add("write", lambda *_: save(var.get(), path))

    refresh = getattr(app, "_update_estimate", None)
    if refresh is not None:
        var.trace_add("write", lambda *_: refresh())

    def run_commands():
        return with_final(app._current_commands(), var.get())

    app._run_commands = run_commands
    app.save_world_command_var = var
    app.FINAL_COMMAND = clean(var.get())
    if refresh is not None:
        refresh()
    return var
