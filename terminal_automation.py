"""Terminal automation: paste one command at a time into the Studio console.

Independent of geometry and command generation.  It only sees a list of strings.

Safety rules implemented here
  * One command per submission (clipboard -> Ctrl+V -> check -> Enter).  Never the whole list.
  * Clipboard is read back and compared before pasting (and re-written if something else changed it).
  * Enter is only pressed once the console input is KNOWN to hold the command: after pasting, the input
    is read back with Ctrl+A, Ctrl+C (a marker is put on the clipboard first, so a copy that did not
    happen cannot be mistaken for success).  A failed paste is cleared and retried; if it keeps failing
    the run stops WITHOUT sending anything.  This matters because the '%' selector refers to the most
    recently created object: a lost 'create' command would apply every following command to the wrong
    shape.  Needs a console that supports Ctrl+A / Ctrl+C on its input; switch it off otherwise.
  * Focus is re-checked (when a checker is supplied) before pasting AND before clearing.
  * Ctrl+A / Delete is refused unless the user has confirmed it is safe in this console.
  * Modifier keys are always released again, even when a key press fails or is aborted.
  * Any error stops the run.  Nothing restarts automatically.
  * Status distinguishes PASTED, SUBMITTED and CONFIRMED.  Without a verifier a command
    can never be CONFIRMED, only SUBMITTED.

Backends (keyboard/clipboard) are injectable so tests never touch the real desktop.
"""
from __future__ import annotations

import enum
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol

from config import AutomationSettings
from validation import ValidationError, validate_commands


# --------------------------------------------------------------------------- errors
class AutomationError(Exception):
    """Base class for every automation failure."""


class AutomationUnavailable(AutomationError):
    """pyautogui / pyperclip missing or no display."""


class ClipboardError(AutomationError):
    pass


class PasteFailed(AutomationError):
    """The command could not be confirmed in the console input; nothing was sent."""


class FocusLost(AutomationError):
    pass


class KeyboardError(AutomationError):
    pass


class ConfirmationTimeout(AutomationError):
    pass


class ConsoleReportedFailure(AutomationError):
    pass


class UnsafeClear(AutomationError):
    pass


# --------------------------------------------------------------------------- states
class RunState(enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    CANCELLED = "cancelled"
    COMPLETE = "complete"


class CmdStatus(enum.Enum):
    PENDING = "pending"
    PASTED = "pasted"  # text is in the console input, Enter not pressed yet
    SUBMITTED = "submitted"  # Enter pressed; result NOT verified
    CONFIRMED = "confirmed"  # a verifier saw success
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class CommandRecord:
    index: int
    text: str
    status: CmdStatus = CmdStatus.PENDING
    error: str = ""
    attempts: int = 0


# --------------------------------------------------------------------------- backends
class Clipboard(Protocol):
    def copy(self, text: str) -> None: ...
    def paste(self) -> str: ...


class Keyboard(Protocol):
    def hotkey(self, *keys: str) -> None: ...
    def press(self, key: str, presses: int = 1) -> None: ...


class PyperclipClipboard:
    """Clipboard access that survives the clipboard being locked for a moment by another program."""

    def __init__(self, retries: int = 3, wait: float = 0.05):
        try:
            import pyperclip  # noqa: WPS433
        except Exception as exc:  # ImportError or backend problems
            raise AutomationUnavailable(f"pyperclip unavailable: {exc}") from exc
        self._pc = pyperclip
        self._retries = max(1, int(retries))
        self._wait = wait

    def _attempt(self, action, what: str):
        last: Optional[Exception] = None
        for attempt in range(self._retries):
            try:
                return action()
            except Exception as exc:  # another program holding the clipboard raises here
                last = exc
                if attempt + 1 < self._retries:
                    time.sleep(self._wait)
        raise ClipboardError(f"could not {what}: {last}") from last

    def copy(self, text: str) -> None:
        self._attempt(lambda: self._pc.copy(text), "write clipboard")

    def paste(self) -> str:
        return self._attempt(self._pc.paste, "read clipboard")


class PyAutoGUIKeyboard:
    """pyautogui keeps its FAILSAFE (mouse to a screen corner aborts) enabled.

    Key chords are sent the way a person types them: the modifiers go down first, are given
    ``chord_settle`` seconds to register, then the last key is held for ``hold`` seconds, and the
    modifiers stay down for ``chord_settle`` more.  A game that polls its input once per frame can
    miss a Ctrl+V whose keys are all down for only a few milliseconds, and then the following Enter
    lands on an empty input.
    """

    def __init__(self, hold: float = 0.05, chord_settle: float = 0.05):
        try:
            import pyautogui  # noqa: WPS433
        except Exception as exc:
            raise AutomationUnavailable(f"pyautogui unavailable: {exc}") from exc
        self._pg = pyautogui
        self._pg.PAUSE = 0.02
        self._hold = hold
        self._settle = chord_settle

    def _release(self, keys) -> None:
        """Lift keys no matter what; the fail-safe is switched off for this so it cannot block it."""
        if not keys:
            return
        failsafe = getattr(self._pg, "FAILSAFE", None)
        try:
            if failsafe is not None:
                self._pg.FAILSAFE = False
            for k in reversed(keys):
                try:
                    self._pg.keyUp(k)
                except Exception:
                    pass
        finally:
            if failsafe is not None:
                self._pg.FAILSAFE = failsafe

    def hotkey(self, *keys: str) -> None:
        *modifiers, last = keys
        down: List[str] = []
        try:
            for k in modifiers:
                self._pg.keyDown(k)
                down.append(k)
            if modifiers:
                time.sleep(self._settle)
            self._pg.keyDown(last)
            down.append(last)
            time.sleep(self._hold)
            self._pg.keyUp(last)
            down.remove(last)
            if modifiers:
                time.sleep(self._settle)
        except Exception as exc:
            raise KeyboardError(f"hotkey {'+'.join(keys)} failed: {exc}") from exc
        finally:
            self._release(down)  # a stuck Ctrl would wreck whatever the user does next

    def press(self, key: str, presses: int = 1) -> None:
        down: List[str] = []
        try:
            for _ in range(presses):
                self._pg.keyDown(key)
                down.append(key)
                time.sleep(self._hold)
                self._pg.keyUp(key)
                down.remove(key)
        except Exception as exc:
            raise KeyboardError(f"key {key} failed: {exc}") from exc
        finally:
            self._release(down)


class PyDirectInputKeyboard(PyAutoGUIKeyboard):
    """Windows only (pip install pydirectinput). Sends scan codes that games accept."""

    def __init__(self, hold: float = 0.05, chord_settle: float = 0.05):
        try:
            import pydirectinput  # noqa: WPS433
        except Exception as exc:
            raise AutomationUnavailable(f"pydirectinput unavailable: {exc}") from exc
        self._pg = pydirectinput
        self._pg.PAUSE = 0  # we already hold/sleep ourselves; the library pause only slows things down
        self._hold = hold
        self._settle = chord_settle


class KeyboardLibraryKeyboard:
    """Fast keyboard backend matching the user's Image-to-Model helper.

    The helper uses the ``keyboard`` package for Ctrl+A, Delete, Ctrl+V and Enter.
    Modifier keys are always released, even when the key injection raises.
    """

    def __init__(self, modifier_hold: float = 0.02):
        try:
            import keyboard  # noqa: WPS433
        except Exception as exc:
            raise AutomationUnavailable(f"keyboard package unavailable: {exc}") from exc
        self._kb = keyboard
        self._modifier_hold = max(0.0, float(modifier_hold))

    def hotkey(self, *keys: str) -> None:
        if not keys:
            raise KeyboardError("empty hotkey")
        *modifiers, last = keys
        # The uploaded helper uses keyboard.press_and_release("ctrl+v") for paste.
        # Keep that as a single chord call for the fastest and most consistent paste.
        if len(modifiers) == 1 and last.casefold() == "v":
            chord = "+".join((*modifiers, last))
            try:
                self._kb.press_and_release(chord)
            except Exception as exc:
                raise KeyboardError(f"hotkey {chord} failed: {exc}") from exc
            return

        # For Ctrl+A / Ctrl+C, mirror the helper's held-modifier sequence so the
        # console has time to register the modifier before and after the key tap.
        pressed = []
        try:
            for modifier in modifiers:
                self._kb.press(modifier)
                pressed.append(modifier)
            if modifiers:
                time.sleep(self._modifier_hold)
            self._kb.press_and_release(last)
            if modifiers:
                time.sleep(self._modifier_hold)
        except Exception as exc:
            raise KeyboardError(f"hotkey {'+'.join(keys)} failed: {exc}") from exc
        finally:
            for modifier in reversed(pressed):
                try:
                    self._kb.release(modifier)
                except Exception:
                    pass

    def press(self, key: str, presses: int = 1) -> None:
        try:
            for _ in range(max(1, int(presses))):
                self._kb.press_and_release(key)
        except Exception as exc:
            raise KeyboardError(f"key {key} failed: {exc}") from exc


def make_window_title_checker(fragment: str) -> Callable[[], Optional[bool]]:
    """Focus checker based on the active window title (needs pygetwindow, Windows/macOS).

    Returns True/False when it can tell, None when it cannot.
    """

    def check() -> Optional[bool]:
        try:
            import pygetwindow  # noqa: WPS433

            window = pygetwindow.getActiveWindow()
        except Exception:
            return None
        if window is None:
            return False
        return fragment.lower() in (window.title or "").lower()

    return check


# --------------------------------------------------------------------------- executor
class Executor:
    """Runs a command list one command at a time.

    ``run()`` blocks and returns when the state becomes PAUSED, ERROR, CANCELLED or
    COMPLETE.  Call it from a worker thread in the GUI.  pause()/cancel() are thread-safe.
    """

    def __init__(
        self,
        commands: List[str],
        settings: AutomationSettings,
        keyboard: Keyboard,
        clipboard: Clipboard,
        *,
        focus_checker: Optional[Callable[[], Optional[bool]]] = None,
        verifier: Optional[Callable[[str], Optional[bool]]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[["Executor"], None]] = None,
        sleep: Optional[Callable[[float], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self.keyboard = keyboard
        self.clipboard = clipboard
        self.focus_checker = focus_checker
        self.verifier = verifier
        self._on_log = on_log
        self._on_progress = on_progress
        self._clock = clock
        self._interrupt = threading.Event()  # set by cancel() to cut waits short
        self._sleep = sleep or (lambda seconds: self._interrupt.wait(seconds))
        self._lock = threading.RLock()
        self._pause_requested = False
        self._cancel_requested = False
        self._unknown_focus_logged = False
        self._markers = itertools.count(1)
        self.paste_retries_used = 0  # pastes that had to be repeated, over the whole run

        cleaned = [c.strip() if isinstance(c, str) else c for c in commands]
        self.commands = validate_commands(cleaned)  # raises ValidationError on empty/multiline
        self.records = [CommandRecord(i, c) for i, c in enumerate(self.commands)]
        self.index = 0
        self.state = RunState.IDLE
        self.last_error = ""
        self.log: List[str] = []
        self._check_settings()

    # -- settings ------------------------------------------------------------
    def _check_settings(self) -> None:
        s = self.settings
        if s.clear_method == "ctrl_a_delete" and not s.clear_confirmed_safe:
            raise UnsafeClear(
                "Ctrl+A / Delete is disabled until you confirm, after a controlled test, "
                "that it only affects the console input."
            )
        if s.paste_modifier not in ("ctrl", "command"):
            raise ValidationError("paste_modifier must be 'ctrl' or 'command'")
        for name in (
            "processing_wait", "delay_between_commands", "processing_timeout",
            "paste_delay", "key_hold", "modifier_hold", "clip_settle",
        ):
            if getattr(s, name) < 0:
                raise ValidationError(f"{name} must not be negative")
        if int(s.paste_retries) != s.paste_retries or not 0 <= s.paste_retries <= 10:
            raise ValidationError("paste_retries must be a whole number from 0 to 10")

    # -- helpers -------------------------------------------------------------
    def _log(self, message: str) -> None:
        self.log.append(message)
        if self._on_log:
            self._on_log(message)

    def _progress(self) -> None:
        if self._on_progress:
            self._on_progress(self)

    @property
    def total(self) -> int:
        return len(self.commands)

    @property
    def current_text(self) -> str:
        return self.commands[self.index] if self.index < self.total else ""

    @property
    def last_attempted(self) -> Optional[CommandRecord]:
        attempted = [r for r in self.records if r.attempts > 0]
        return attempted[-1] if attempted else None

    def summary(self) -> dict:
        counts = {s: 0 for s in CmdStatus}
        for r in self.records:
            counts[r.status] += 1
        return {s.value: n for s, n in counts.items()}

    # -- user controls (thread-safe) -------------------------------------------
    def pause(self) -> None:
        with self._lock:
            if self.state == RunState.RUNNING:
                self._pause_requested = True
                self._log("pause requested; will stop after the current command")

    def cancel(self) -> None:
        with self._lock:
            self._cancel_requested = True
            self._interrupt.set()
            if self.state in (RunState.PAUSED, RunState.ERROR, RunState.IDLE):
                self.state = RunState.CANCELLED
                self._log("cancelled")
                self._progress()

    def retry_current(self) -> None:
        """After an ERROR: re-run the current command from its first step (on next run())."""
        with self._lock:
            if self.state != RunState.ERROR:
                raise AutomationError("retry is only available after an error")
            rec = self.records[self.index]
            if rec.status in (CmdStatus.SUBMITTED, CmdStatus.CONFIRMED):
                self._log(
                    f"WARNING: command {self.index + 1} was already submitted; retrying may run it twice"
                )
            rec.status, rec.error = CmdStatus.PENDING, ""
            self.state = RunState.PAUSED
            self.last_error = ""
        self._progress()

    def continue_from_next(self) -> None:
        """After an ERROR: leave the current command as it is and continue with the next one."""
        with self._lock:
            if self.state != RunState.ERROR:
                raise AutomationError("continue is only available after an error")
            rec = self.records[self.index]
            if rec.attempts == 0:
                raise AutomationError("nothing was attempted for this command yet; use retry instead")
            if rec.status in (CmdStatus.PENDING, CmdStatus.FAILED, CmdStatus.PASTED):
                rec.status = CmdStatus.SKIPPED
            self.index += 1
            self.state = RunState.PAUSED
            self.last_error = ""
        self._progress()

    # -- main loop -----------------------------------------------------------
    def start(self, countdown_cb: Optional[Callable[[int], None]] = None) -> RunState:
        """Begin a fresh run: countdown so the user can focus the console, then run()."""
        if self.state != RunState.IDLE:
            raise AutomationError(f"cannot start from state {self.state.value}; create a new Executor")
        if not self.commands:
            raise ValidationError("no commands to run")
        self._log(f"starting: {self.total} commands. Focus the console input now.")
        for remaining in range(int(self.settings.focus_countdown), 0, -1):
            if countdown_cb:
                countdown_cb(remaining)
            self._sleep(1.0)
            if self._cancel_requested:
                self.state = RunState.CANCELLED
                self._log("cancelled during countdown")
                self._progress()
                return self.state
        try:
            self._check_focus("before starting")
        except FocusLost as exc:
            return self._fail(str(exc), record=None)
        self.state = RunState.PAUSED
        return self.run()

    def resume(self) -> RunState:
        return self.run()

    def run(self) -> RunState:
        with self._lock:
            if self.state not in (RunState.PAUSED, RunState.IDLE):
                raise AutomationError(f"cannot run from state {self.state.value}")
            if self._cancel_requested:
                self.state = RunState.CANCELLED
                return self.state
            self._pause_requested = False
            self.state = RunState.RUNNING
        self._progress()
        while self.index < self.total:
            if self._cancel_requested:
                return self._set_final(RunState.CANCELLED, "cancelled")
            if self._pause_requested:
                return self._set_final(RunState.PAUSED, f"paused before command {self.index + 1}")
            rec = self.records[self.index]
            try:
                self._execute(rec)
            except AutomationError as exc:
                if self._cancel_requested:
                    return self._set_final(RunState.CANCELLED, "cancelled")
                return self._fail(str(exc), rec)
            self.index += 1
            self._progress()
            if self.index < self.total:
                self._sleep(self.settings.delay_between_commands)
        if self._cancel_requested:
            return self._set_final(RunState.CANCELLED, "cancelled")
        return self._set_final(RunState.COMPLETE, self._completion_message())

    def _completion_message(self) -> str:
        s = self.summary()
        message = (
            f"finished: {s['confirmed']} confirmed, {s['submitted']} submitted but UNVERIFIED, "
            f"{s['skipped']} skipped, {s['failed']} failed"
        )
        if self.paste_retries_used:
            message += f"; {self.paste_retries_used} paste(s) had to be repeated"
        return message

    def _set_final(self, state: RunState, message: str) -> RunState:
        self.state = state
        self._log(message)
        self._progress()
        return state

    def _fail(self, message: str, record: Optional[CommandRecord]) -> RunState:
        self.last_error = message
        if record is not None:
            record.error = message
            if record.status in (CmdStatus.PENDING, CmdStatus.PASTED):
                record.status = CmdStatus.FAILED
            self._log(
                f"ERROR at command {record.index + 1} ({record.status.value}): {message} | {record.text}"
            )
        else:
            self._log(f"ERROR: {message}")
        self.state = RunState.ERROR
        self._progress()
        return self.state

    # -- one command ---------------------------------------------------------
    def _check_focus(self, when: str) -> None:
        if self.focus_checker is None:
            if not self._unknown_focus_logged:
                self._log("focus cannot be checked automatically; relying on the start countdown")
                self._unknown_focus_logged = True
            return
        result = self.focus_checker()
        if result is False:
            raise FocusLost(f"console input lost focus ({when}); nothing was sent")
        if result is None and not self._unknown_focus_logged:
            self._log("focus checker could not determine the active window")
            self._unknown_focus_logged = True

    def _execute(self, rec: CommandRecord) -> None:
        rec.attempts += 1
        text = rec.text.strip()
        if not text:
            raise ValidationError("empty command")

        # 1-3. Fast mode does its one focus check immediately before its clear/paste sequence.
        # Verified mode uses the original focus check and read-back/retry path.
        if self.settings.verify_paste:
            self._check_focus(f"before command {rec.index + 1}")
            self._paste_command(rec, text)
        else:
            self._fast_paste_command(rec, text)
        rec.status = CmdStatus.PASTED
        self._progress()

        # 4. submit
        self.keyboard.press("enter")
        rec.status = CmdStatus.SUBMITTED
        suffix = " (fast; paste not read back)" if not self.settings.verify_paste else ""
        self._log(f"submitted {rec.index + 1}/{self.total}{suffix}: {text}")
        self._progress()

        # 5. wait for processing / confirm
        self._sleep(self.settings.processing_wait)
        self._confirm(rec, text)

        # Verified mode clears after submission. Fast mode clears immediately before the NEXT
        # command, exactly like the uploaded helper, so it does not add an extra post-Enter step.
        if self.settings.verify_paste:
            self._clear(text)

    def _fast_paste_command(self, rec: CommandRecord, text: str) -> None:
        """Fast direct-paste path based on the uploaded Image-to-Model implementation."""
        s = self.settings
        # The uploaded helper writes the clipboard first, then clears the console input.
        self.clipboard.copy(text)
        self._check_focus(f"before clearing input for command {rec.index + 1}")

        if s.clear_method == "ctrl_a_delete":
            if not s.clear_confirmed_safe:
                raise UnsafeClear("fast paste uses Ctrl+A / Delete, but that action is not confirmed safe")
            self.keyboard.hotkey(s.paste_modifier, "a")
            self._sleep(s.paste_delay)
            self.keyboard.press("delete")
        elif s.clear_method == "backspace_count":
            # After Enter, some consoles retain the previous command in the input field.
            # Delete exactly the previous command length; first command assumes a blank input.
            previous = self.records[rec.index - 1].text if rec.index > 0 else ""
            if previous:
                self.keyboard.press("backspace", presses=len(previous))
        elif s.clear_method != "none":  # pragma: no cover - guarded by config validation
            raise UnsafeClear(f"unknown clear method {s.clear_method}")

        self._sleep(s.paste_delay)
        self.keyboard.hotkey(s.paste_modifier, "v")
        self._sleep(s.paste_delay)  # let the game register Ctrl+V before Enter


    def _copy_to_clipboard(self, text: str) -> None:
        """Write the command to the clipboard and make sure it is still there (nothing else replaced it)."""
        for attempt in range(3):
            self.clipboard.copy(text)
            self._sleep(self.settings.clip_settle)
            if self.clipboard.paste() == text:
                return
            self._sleep(self.settings.clip_settle * (attempt + 1))
        raise ClipboardError("clipboard content differs from the command; not pasting")

    def _read_back(self, text: str):
        """Read the console input back through the clipboard: (matches, why not, characters seen).

        A marker goes on the clipboard first, so a Ctrl+C that did nothing (empty input, or a console
        that cannot copy) leaves the marker behind instead of the stale command and is never mistaken
        for success.
        """
        mod = self.settings.paste_modifier
        marker = f"<<shape-builder-check-{next(self._markers)}>>"
        self.clipboard.copy(marker)
        self._sleep(self.settings.clip_settle)
        self.keyboard.hotkey(mod, "a")
        self.keyboard.hotkey(mod, "c")
        self._sleep(self.settings.clip_settle)
        got = self.clipboard.paste()
        if got.strip() == text:
            return True, "", len(text)
        if got == marker:
            return False, "nothing could be read back from the input", len(text)
        seen = got.strip()
        shown = seen if len(seen) <= 60 else seen[:57] + "..."
        return False, f"the input reads {shown!r}", len(seen)

    def _clear_for_retry(self, text: str, seen: int) -> None:
        """Empty the input before pasting again, so a half-arrived or doubled paste cannot be sent."""
        s = self.settings
        if s.clear_confirmed_safe:
            self.keyboard.hotkey(s.paste_modifier, "a")
            self.keyboard.press("backspace")
        else:
            # one backspace per character we saw (a selection, if any, goes with the first one)
            self.keyboard.press("backspace", presses=max(len(text), seen))

    def _paste_command(self, rec: CommandRecord, text: str) -> None:
        s = self.settings
        attempts = 1 + (int(s.paste_retries) if s.verify_paste else 0)
        reason, seen = "", len(text)
        for attempt in range(attempts):
            if self._cancel_requested:
                raise AutomationError("cancelled")
            if attempt:
                self.paste_retries_used += 1
                self._log(
                    f"command {rec.index + 1}: paste not confirmed ({reason}); "
                    f"clearing the input and retrying ({attempt}/{attempts - 1})"
                )
                self._check_focus("before retrying the paste")
                self._clear_for_retry(text, seen)
                self._sleep(s.paste_delay)
                self._check_focus("before retrying the paste")
            self._copy_to_clipboard(text)
            self.keyboard.hotkey(s.paste_modifier, "v")
            self._sleep(s.paste_delay)  # let the game register the paste
            if not s.verify_paste:
                return
            ok, reason, seen = self._read_back(text)
            if ok:
                return
        raise PasteFailed(
            f"the command could not be pasted into the console after {attempts} attempt(s) "
            f"({reason}); nothing was sent. If this console does not support Ctrl+C on its input, "
            f"untick 'Verify paste' on the Automation tab."
        )

    def _confirm(self, rec: CommandRecord, text: str) -> None:
        if self.verifier is None:
            return  # stays SUBMITTED: success could not be verified
        deadline = self._clock() + self.settings.processing_timeout
        while True:
            verdict = self.verifier(text)
            if verdict is True:
                rec.status = CmdStatus.CONFIRMED
                return
            if verdict is False:
                raise ConsoleReportedFailure("the console reported that the command failed")
            if self._clock() >= deadline:
                raise ConfirmationTimeout(
                    f"no confirmation within {self.settings.processing_timeout:g}s "
                    "(command was submitted; its result is unknown)"
                )
            self._sleep(0.05)

    def _clear(self, text: str) -> None:
        method = self.settings.clear_method
        if method == "none":
            return
        # Never send destructive keys unless focus is still believed to be on the input.
        self._check_focus("before clearing the input")
        if method == "ctrl_a_delete":
            if not self.settings.clear_confirmed_safe:
                raise UnsafeClear("Ctrl+A / Delete not confirmed safe")
            self.keyboard.hotkey("ctrl", "a")
            # Backspace instead of Delete: with scan-code input, Delete (0x53) can arrive as the
            # numpad "." key, which typed a stray "." into the console.
            self.keyboard.press("backspace")
        elif method == "backspace_count":
            # Removes only as many characters as we typed, so it cannot reach other content
            # beyond the input even if focus drifted by one control.  (No End key: it shares a
            # scan code with numpad 1.  The cursor is already at the end after a paste.)
            self.keyboard.press("backspace", presses=len(text))
        else:  # pragma: no cover - guarded by AppConfig.validate
            raise UnsafeClear(f"unknown clear method {method}")
