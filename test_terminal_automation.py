"""Tests for the paste / verify / retry logic, against a simulated console (no real desktop is touched)."""
import sys
import types

import pytest

import terminal_automation as ta
from config import AutomationSettings
from terminal_automation import (
    ClipboardError,
    CmdStatus,
    Executor,
    KeyboardError,
    PasteFailed,
    PyAutoGUIKeyboard,
    PyperclipClipboard,
    RunState,
)
from validation import ValidationError

COMMANDS = [
    "create 1 part 0 0 0",
    "size 1 % 4 4 4",
    "color 1 % 163 162 165",
    "move 1 % 2 2 2 0 0 0",
]


# ------------------------------------------------------------------ a simulated console
class FakeConsole:
    """A one-line text box plus the system clipboard.

    Ctrl+V pastes, Ctrl+A selects everything, Ctrl+C copies the selection, Backspace deletes the
    selection or the last character, Enter submits the line.  Failures are injected by paste index
    (0 = the first Ctrl+V of the run) through the ``drop`` / ``partial`` / ``double`` predicates.
    """

    def __init__(self, drop=None, partial=None, double=None, copy_works=True, clobber=None, deselect_on_copy=False):
        self.text, self.selected = "", False
        self.clip = ""
        self.submitted = []  # every line Enter sent, empty ones included
        self.events = []  # keyboard / clipboard / sleep events in order
        self.pastes = 0
        self.copy_works = copy_works
        self.deselect_on_copy = deselect_on_copy  # some input boxes drop the selection after a copy
        self.drop = drop or (lambda i: False)
        self.partial = partial or (lambda i: False)
        self.double = double or (lambda i: False)
        self.clobber = clobber or (lambda n: False)  # n-th clipboard READ returns something else
        self.reads = 0
        self.keyboard, self.clipboard = self._Keyboard(self), self._Clipboard(self)

    def sleep(self, seconds):
        self.events.append(("sleep", seconds))

    def _insert(self, s):
        self.text = s if self.selected else self.text + s
        self.selected = False

    class _Keyboard:
        def __init__(self, outer):
            self.o = outer

        def hotkey(self, *keys):
            o = self.o
            o.events.append(("hotkey",) + keys)
            letter = keys[-1]
            if letter == "v":
                i, o.pastes = o.pastes, o.pastes + 1
                if o.drop(i):
                    return
                if o.partial(i):
                    o._insert(o.clip[: max(1, len(o.clip) // 2)])
                elif o.double(i):
                    o._insert(o.clip * 2)
                else:
                    o._insert(o.clip)
            elif letter == "a":
                o.selected = True
            elif letter == "c":
                if o.copy_works and o.selected and o.text:
                    o.clip = o.text
                    o.selected = o.selected and not o.deselect_on_copy

        def press(self, key, presses=1):
            o = self.o
            o.events.append(("press", key, presses))
            if key == "backspace":
                for _ in range(presses):
                    if o.selected:
                        o.text, o.selected = "", False
                    else:
                        o.text = o.text[:-1]
            elif key in ("enter",):
                o.submitted.append(o.text)
                o.text, o.selected = "", False
            elif key == "delete":
                if o.selected:
                    o.text, o.selected = "", False
                else:
                    o.text = ""

    class _Clipboard:
        def __init__(self, outer):
            self.o = outer

        def copy(self, text):
            self.o.events.append(("copy", text))
            self.o.clip = text

        def paste(self):
            o = self.o
            o.reads += 1
            if o.clobber(o.reads):
                return "something else copied by another program"
            return o.clip


def make(console, commands=COMMANDS, **settings):
    # This file exercises the legacy verified/read-back path; the application now defaults to fast paste.
    settings.setdefault("verify_paste", True)
    settings.setdefault("paste_retries", 2)
    s = AutomationSettings(**settings)
    return Executor(list(commands), s, console.keyboard, console.clipboard, sleep=console.sleep)


# ------------------------------------------------------------------ the normal case
def test_clean_run_sends_every_command_once_in_order():
    console = FakeConsole()
    ex = make(console)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS
    assert ex.paste_retries_used == 0
    assert all(r.status == CmdStatus.SUBMITTED for r in ex.records)
    assert "repeated" not in ex.log[-1]


def test_fast_mode_matches_uploaded_clipboard_clear_paste_enter_sequence():
    console = FakeConsole()
    ex = make(console, verify_paste=False, clear_method="ctrl_a_delete")
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS
    assert console.reads == 0  # fast mode never reads the clipboard/input back
    for i in range(len(COMMANDS)):
        start = console.events.index(("copy", COMMANDS[i]))
        stop = next((j for j in range(start + 1, len(console.events))
                     if console.events[j] == ("press", "enter", 1)), len(console.events))
        chunk = console.events[start:stop + 1]
        assert ("hotkey", "ctrl", "a") in chunk
        assert ("press", "delete", 1) in chunk
        assert ("hotkey", "ctrl", "v") in chunk
        assert chunk[-1] == ("press", "enter", 1)


def test_enter_is_only_pressed_after_the_paste_was_read_back():
    console = FakeConsole()
    make(console, commands=COMMANDS[:1]).start()
    ev = console.events
    first = lambda e: ev.index(e)
    paste = first(("hotkey", "ctrl", "v"))
    select, copy = first(("hotkey", "ctrl", "a")), first(("hotkey", "ctrl", "c"))
    enter = first(("press", "enter", 1))
    assert paste < select < copy < enter
    assert ("sleep", AutomationSettings().paste_delay) in ev[paste:select]  # the game gets time to take the paste
    assert ("sleep", AutomationSettings().clip_settle) in ev[copy:enter]  # and time to copy before we read


def test_the_clipboard_is_set_and_settled_before_pasting():
    console = FakeConsole()
    make(console, commands=COMMANDS[:1]).start()
    ev = console.events
    write = ev.index(("copy", COMMANDS[0]))
    paste = ev.index(("hotkey", "ctrl", "v"))
    assert ("sleep", AutomationSettings().clip_settle) in ev[write:paste]


# ------------------------------------------------------------------ paste failures
def test_dropped_pastes_are_detected_and_retried_and_no_empty_command_is_ever_sent():
    console = FakeConsole(drop=lambda i: i in (0, 3))  # first paste of command 1 and of command 3 are lost
    ex = make(console)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS
    assert "" not in console.submitted
    assert ex.paste_retries_used == 2
    assert "2 paste(s) had to be repeated" in ex.log[-1]
    assert any("paste not confirmed" in line for line in ex.log)


def test_a_half_arrived_paste_is_cleared_not_sent_and_not_completed_with_a_second_paste():
    console = FakeConsole(partial=lambda i: i == 1)
    ex = make(console)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS  # never "size 1 % 4" and never a doubled line
    assert ex.paste_retries_used == 1
    assert any("the input reads" in line for line in ex.log)


def test_the_retry_clears_the_input_even_when_the_console_drops_the_selection_after_copying():
    # Without the clear, the second paste would be appended to the half that arrived the first time.
    console = FakeConsole(partial=lambda i: i == 0, deselect_on_copy=True)
    ex = make(console, commands=COMMANDS[:1])
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS[:1]
    assert ex.paste_retries_used == 1


def test_a_doubled_paste_is_cleared_and_retried():
    console = FakeConsole(double=lambda i: i == 2)
    ex = make(console)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS
    assert ex.paste_retries_used == 1


def test_a_clipboard_overwritten_by_another_program_is_rewritten_before_pasting():
    console = FakeConsole(clobber=lambda n: n in (1, 2))  # the first two reads return somebody else's text
    ex = make(console, commands=COMMANDS[:2])
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS[:2]
    assert ex.paste_retries_used == 0  # it was caught before pasting, not after


def test_a_paste_that_keeps_failing_stops_the_run_without_sending_anything():
    # command 2's three attempts (paste indices 1, 2, 3) are all lost.  With a stale command still on the
    # clipboard, a read-back that did not use a marker would wrongly look successful here.
    console = FakeConsole(drop=lambda i: i in (1, 2, 3))
    ex = make(console)
    assert ex.start() == RunState.ERROR
    assert console.submitted == COMMANDS[:1]  # only command 1; nothing empty, nothing for command 2
    assert ex.index == 1 and ex.records[1].status == CmdStatus.FAILED
    assert "could not be pasted" in ex.last_error and "after 3 attempt(s)" in ex.last_error
    assert ex.paste_retries_used == 2

    # the user fixes whatever it was and retries the current command: the run carries on cleanly
    console.drop = lambda i: False
    ex.retry_current()
    assert ex.resume() == RunState.COMPLETE
    assert console.submitted == COMMANDS


def test_retries_can_be_turned_down_or_off():
    console = FakeConsole(drop=lambda i: i == 0)
    ex = make(console, paste_retries=0)
    assert ex.start() == RunState.ERROR and console.submitted == []
    assert "after 1 attempt(s)" in ex.last_error

    console = FakeConsole(drop=lambda i: i in (0, 1, 2))
    ex = make(console, paste_retries=3, commands=COMMANDS[:1])
    assert ex.start() == RunState.COMPLETE and console.submitted == COMMANDS[:1]
    assert ex.paste_retries_used == 3


# ------------------------------------------------------------------ consoles that cannot copy
def test_a_console_that_cannot_copy_fails_safely_and_says_how_to_switch_the_check_off():
    console = FakeConsole(copy_works=False)  # pasting works, but Ctrl+C gives nothing back
    ex = make(console)
    assert ex.start() == RunState.ERROR
    assert console.submitted == []
    assert "untick 'Verify paste'" in ex.last_error
    assert "nothing could be read back" in ex.last_error


def test_with_verification_off_the_same_console_works():
    console = FakeConsole(copy_works=False)
    ex = make(console, verify_paste=False)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS
    before_enter = console.events[: console.events.index(("press", "enter", 1))]
    assert ("hotkey", "ctrl", "a") in before_enter  # input is cleared before the fast paste
    assert ("hotkey", "ctrl", "c") not in before_enter  # no Ctrl+C read-back in fast mode


def test_without_verification_a_lost_paste_still_sends_an_empty_line():
    # the failure this whole feature exists to prevent, kept as documentation of what 'off' means
    console = FakeConsole(drop=lambda i: i == 1)
    ex = make(console, verify_paste=False)
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == [COMMANDS[0], "", COMMANDS[2], COMMANDS[3]]


# ------------------------------------------------------------------ clearing before a retry
def test_retry_clearing_uses_select_all_when_that_is_confirmed_safe():
    console = FakeConsole()
    console.text = "garbage left behind"
    ex = make(console)
    ex._clear_for_retry("create 1 part 0 0 0", 19)
    assert console.text == ""
    assert ("hotkey", "ctrl", "a") in console.events


def test_retry_clearing_without_confirmation_only_counts_backspaces():
    console = FakeConsole()
    console.text = "x" * 40  # a mess, longer than the command
    ex = make(console, clear_confirmed_safe=False, clear_method="backspace_count")
    ex._clear_for_retry("create 1 part 0 0 0", 40)
    assert console.text == ""
    assert ("hotkey", "ctrl", "a") not in console.events  # the destructive shortcut stays off
    assert ("press", "backspace", 40) in console.events  # as many as the longer of command / what was seen


def test_a_paste_retry_works_when_select_all_delete_is_not_confirmed():
    console = FakeConsole(double=lambda i: i == 0)
    ex = make(console, clear_confirmed_safe=False, clear_method="backspace_count", commands=COMMANDS[:1])
    assert ex.start() == RunState.COMPLETE
    assert console.submitted == COMMANDS[:1]


# ------------------------------------------------------------------ settings
@pytest.mark.parametrize(
    "bad",
    [dict(paste_retries=-1), dict(paste_retries=11), dict(paste_retries=1.5),
     dict(modifier_hold=-0.1), dict(clip_settle=-1.0), dict(paste_delay=-0.01), dict(key_hold=-1.0)],
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValidationError):
        make(FakeConsole(), **bad)


def test_old_config_files_without_the_new_fields_still_load():
    from config import AppConfig

    cfg = AppConfig.from_dict({"automation": {"processing_wait": 0.7, "key_hold": 0.1}})
    assert cfg.automation.processing_wait == 0.7 and cfg.automation.key_hold == 0.1
    assert cfg.automation.verify_paste is False and cfg.automation.paste_retries == 0
    assert cfg.automation.input_backend == "keyboard"


# ------------------------------------------------------------------ the keyboard chord
class FakePyAutoGUI(types.ModuleType):
    """Stands in for pyautogui / pydirectinput and records every key event with the sleeps between them."""

    def __init__(self, fail_on=None):
        super().__init__("pyautogui")
        self.PAUSE, self.FAILSAFE = 0.1, True
        self.events, self.fail_on = [], fail_on

    def keyDown(self, k):
        if self.fail_on == ("down", k):
            raise RuntimeError("blocked")
        self.events.append(("down", k))

    def keyUp(self, k):
        if self.fail_on == ("up", k):
            self.fail_on = None  # the first release attempt fails
            self.events.append(("up-failed", k))
            raise RuntimeError("blocked")
        self.events.append(("up", k, self.FAILSAFE))


@pytest.fixture
def fake_pg(monkeypatch):
    def install(**kwargs):
        pg = FakePyAutoGUI(**kwargs)
        monkeypatch.setitem(sys.modules, "pyautogui", pg)
        monkeypatch.setattr(ta.time, "sleep", lambda s: pg.events.append(("sleep", s)))
        return pg

    return install


def test_ctrl_v_is_a_real_chord_with_the_modifier_held_before_and_after(fake_pg):
    pg = fake_pg()
    PyAutoGUIKeyboard(hold=0.03, chord_settle=0.04).hotkey("ctrl", "v")
    assert [e[:2] for e in pg.events] == [
        ("down", "ctrl"), ("sleep", 0.04), ("down", "v"), ("sleep", 0.03), ("up", "v"), ("sleep", 0.04), ("up", "ctrl"),
    ]


def test_a_single_key_press_has_no_chord_delays(fake_pg):
    pg = fake_pg()
    PyAutoGUIKeyboard(hold=0.03, chord_settle=0.04).press("enter", presses=2)
    assert [e[:2] for e in pg.events] == [
        ("down", "enter"), ("sleep", 0.03), ("up", "enter"), ("down", "enter"), ("sleep", 0.03), ("up", "enter"),
    ]


def test_ctrl_is_released_even_when_the_letter_cannot_be_pressed(fake_pg):
    pg = fake_pg(fail_on=("down", "v"))
    with pytest.raises(KeyboardError):
        PyAutoGUIKeyboard().hotkey("ctrl", "v")
    assert ("up", "ctrl", False) in pg.events  # released, with the fail-safe switched off for the release
    assert pg.FAILSAFE is True  # and switched back on afterwards


def test_a_key_that_failed_to_come_up_is_released_again(fake_pg):
    pg = fake_pg(fail_on=("up", "v"))
    with pytest.raises(KeyboardError):
        PyAutoGUIKeyboard().hotkey("ctrl", "v")
    ups = [e for e in pg.events if e[0] == "up"]
    assert {e[1] for e in ups} == {"v", "ctrl"}  # both were let go in the end
    assert pg.FAILSAFE is True


def test_the_pydirectinput_keyboard_uses_the_same_chord(monkeypatch):
    pdi = FakePyAutoGUI()
    pdi.__name__ = "pydirectinput"
    monkeypatch.setitem(sys.modules, "pydirectinput", pdi)
    monkeypatch.setattr(ta.time, "sleep", lambda s: pdi.events.append(("sleep", s)))
    kb = ta.PyDirectInputKeyboard(hold=0.02, chord_settle=0.05)
    assert pdi.PAUSE == 0
    kb.hotkey("ctrl", "a")
    assert [e[:2] for e in pdi.events][:3] == [("down", "ctrl"), ("sleep", 0.05), ("down", "a")]


# ------------------------------------------------------------------ the clipboard
class FakePyperclip(types.ModuleType):
    def __init__(self, failures):
        super().__init__("pyperclip")
        self.failures, self.value, self.calls = failures, "", 0

    def _maybe_fail(self):
        self.calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("clipboard is locked by another program")

    def copy(self, text):
        self._maybe_fail()
        self.value = text

    def paste(self):
        self._maybe_fail()
        return self.value


def test_a_briefly_locked_clipboard_is_retried(monkeypatch):
    pc = FakePyperclip(failures=2)
    monkeypatch.setitem(sys.modules, "pyperclip", pc)
    monkeypatch.setattr(ta.time, "sleep", lambda s: None)
    clip = PyperclipClipboard()
    clip.copy("hello")
    assert pc.value == "hello" and pc.calls == 3
    pc.failures = 1
    assert clip.paste() == "hello"


def test_a_clipboard_that_stays_locked_gives_a_clear_error(monkeypatch):
    pc = FakePyperclip(failures=99)
    monkeypatch.setitem(sys.modules, "pyperclip", pc)
    monkeypatch.setattr(ta.time, "sleep", lambda s: None)
    with pytest.raises(ClipboardError, match="could not write clipboard: clipboard is locked"):
        PyperclipClipboard().copy("hello")
    assert pc.calls == 3  # three tries, not forever


def test_keyboard_library_backend_uses_uploaded_helper_key_sequence(monkeypatch):
    events = []

    class FakeKeyboardModule:
        @staticmethod
        def press(key):
            events.append(("press", key))

        @staticmethod
        def press_and_release(key):
            events.append(("press_and_release", key))

        @staticmethod
        def release(key):
            events.append(("release", key))

    monkeypatch.setitem(sys.modules, "keyboard", FakeKeyboardModule)
    backend = ta.KeyboardLibraryKeyboard(modifier_hold=0)
    backend.hotkey("ctrl", "a")
    backend.press("delete")
    backend.hotkey("ctrl", "v")
    backend.press("enter")

    assert events == [
        ("press", "ctrl"),
        ("press_and_release", "a"),
        ("release", "ctrl"),
        ("press_and_release", "delete"),
        ("press_and_release", "ctrl+v"),
        ("press_and_release", "enter"),
    ]
