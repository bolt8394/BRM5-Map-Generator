"""How long will typing the commands into the game take?

The estimate runs the REAL Executor against a simulated keyboard, clipboard and clock, so it follows
exactly the same steps (paste, read-back, Enter, clear, waits) as a real run and can never drift from it.
Only the happy path is modelled: a paste that has to be repeated adds time, and the real key press
overhead of the operating system is not included.
"""
from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence

from config import AutomationSettings
from terminal_automation import Executor, RunState

_PYAUTOGUI_PAUSE = 0.02  # pyautogui sleeps this long after EVERY keyDown/keyUp call; pydirectinput is set to 0


class _Sim:
    """A console input + clipboard + clock in one object (so Ctrl+V / Ctrl+C behave like the real thing)."""

    def __init__(self, hold: float, settle: float, pause: float):
        self.now = 0.0
        self.input = ""
        self.selected = False
        self.clip = ""
        self._hold, self._settle, self._pause = hold, settle, pause

    # clock
    def sleep(self, seconds: float) -> None:
        self.now += seconds

    # clipboard
    def copy(self, text: str) -> None:
        self.clip = text

    def paste(self) -> str:
        return self.clip

    # keyboard
    def hotkey(self, *keys: str) -> None:
        *mods, last = keys
        self.now += self._pause * (len(mods) + 2) + self._hold + (2 * self._settle if mods else 0.0)
        if last == "a":
            self.selected = True
        elif last == "v":
            self.input = self.clip if self.selected else self.input + self.clip
            self.selected = False
        elif last == "c":
            self.clip = self.input

    def press(self, key: str, presses: int = 1) -> None:
        self.now += presses * (self._hold + 2 * self._pause)
        if key in ("enter",):
            self.input = ""
            self.selected = False
        elif key in ("backspace", "delete"):
            if self.selected:
                self.input = ""
                self.selected = False
            else:
                self.input = self.input[:-presses] if presses else self.input


def _simulate(commands: Sequence[str], settings: AutomationSettings) -> float:
    pause = _PYAUTOGUI_PAUSE if settings.input_backend == "pyautogui" else 0.0
    sim = _Sim(settings.key_hold, settings.modifier_hold, pause)
    executor = Executor(list(commands), settings, sim, sim, sleep=sim.sleep, clock=lambda: sim.now)
    state = executor.run()
    if state != RunState.COMPLETE:  # pragma: no cover - the simulation has no failure source
        raise RuntimeError(f"simulated run ended in state {state.value}: {executor.last_error}")
    return sim.now


def estimate_run_seconds(commands: Sequence[str], settings: AutomationSettings, include_countdown: bool = True) -> float:
    """Seconds to type ``commands`` with ``settings`` (including the focus countdown by default)."""
    n = len(commands)
    if n == 0:
        return 0.0
    # Every command costs the same, so two simulated commands give the exact per-command time.
    sample = commands[0] if commands[0].strip() else "x"
    one = _simulate([sample], settings)
    if n == 1:
        total = one
    else:
        two = _simulate([sample, sample], settings)
        total = one + (n - 1) * (two - one)
    if include_countdown:
        total += max(int(settings.focus_countdown), 0)
    return total


def format_duration(seconds: float) -> str:
    """'45 s', '3 min 20 s', '1 h 05 min'."""
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"
