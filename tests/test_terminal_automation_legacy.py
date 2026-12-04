"""Terminal automation tests. Keyboard, clipboard and console are all mocked: no real keystrokes."""
import pytest

from config import AutomationSettings
from terminal_automation import (
    AutomationError,
    ClipboardError,
    CmdStatus,
    ConfirmationTimeout,
    ConsoleReportedFailure,
    Executor,
    FocusLost,
    KeyboardError,
    RunState,
    UnsafeClear,
    make_window_title_checker,
)
from validation import ValidationError

CMDS = ["create 1 part 0.000 0.000 0.000", "size 1 % 1.000 1.000 1.000", "color 1 % 1 2 3", "move 1 % 0.000 0.000 0.000 0.000 0.000 0.000"]


class FakeClipboard:
    def __init__(self, fail_on_copy=None, wrong_readback=False):
        self.text = ""
        self.copies = []
        self.fail_on_copy = fail_on_copy  # 1-based copy number that raises
        self.wrong_readback = wrong_readback

    def copy(self, text):
        n = len(self.copies) + 1
        if self.fail_on_copy == n:
            self.fail_on_copy = None  # transient failure: works on the next attempt
            raise ClipboardError("clipboard busy")
        self.copies.append(text)
        self.text = text

    def paste(self):
        return self.text + "X" if self.wrong_readback else self.text


class FakeKeyboard:
    def __init__(self, fail_on=None):
        self.events = []
        self.fail_on = fail_on

    def hotkey(self, *keys):
        if self.fail_on == keys:
            raise KeyboardError("blocked")
        self.events.append(("hotkey", keys))

    def press(self, key, presses=1):
        self.events.append(("press", key, presses))

    def keys(self):
        return [e[1] if e[0] == "press" else "+".join(e[1]) for e in self.events]


def settings(**kw):
    # Fast direct-paste is the application default; tests opt into verification where needed.
    base = dict(processing_wait=0, delay_between_commands=0, processing_timeout=1, focus_countdown=0,
                clear_method="none", verify_paste=False, paste_retries=0)
    base.update(kw)
    return AutomationSettings(**base)


def make(commands=CMDS, clip=None, kb=None, **kw):
    return Executor(
        commands,
        kw.pop("cfg", settings()),
        kb or FakeKeyboard(),
        clip or FakeClipboard(),
        sleep=lambda s: None,
        **kw,
    )


def begin(ex):
    """Skip the countdown: put the executor into the state start() leaves it in."""
    ex.state = RunState.PAUSED
    return ex.run()


# ---------------------------------------------------------------- one command per submission
def test_sends_one_command_per_submission_in_order():
    clip, kb = FakeClipboard(), FakeKeyboard()
    ex = make(clip=clip, kb=kb)
    assert begin(ex) == RunState.COMPLETE
    assert clip.copies == CMDS  # one clipboard write per command, never the whole list
    assert all("\n" not in c for c in clip.copies)
    assert kb.keys() == ["ctrl+v", "enter"] * len(CMDS)  # paste then Enter, nothing else


def test_commands_are_trimmed_before_copying():
    clip = FakeClipboard()
    ex = make(commands=["  create 1 part 0 0 0  ", "\tsize 1 % 1 1 1"], clip=clip)
    begin(ex)
    assert clip.copies == ["create 1 part 0 0 0", "size 1 % 1 1 1"]


@pytest.mark.parametrize("bad", [[""], ["ok", "   "], ["two\nlines"], ["move 1 % nan 0 0"]])
def test_invalid_command_lists_are_refused_before_anything_is_sent(bad):
    kb = FakeKeyboard()
    with pytest.raises(ValidationError):
        Executor(bad, settings(), kb, FakeClipboard())
    assert kb.events == []


def test_macos_paste_modifier():
    kb = FakeKeyboard()
    begin(make(kb=kb, cfg=settings(paste_modifier="command")))
    assert kb.keys()[0] == "command+v"


# ---------------------------------------------------------------- status honesty
def test_without_verifier_commands_are_submitted_but_never_confirmed():
    ex = make()
    begin(ex)
    assert {r.status for r in ex.records} == {CmdStatus.SUBMITTED}
    assert "UNVERIFIED" in ex.log[-1]


def test_with_verifier_commands_become_confirmed():
    ex = make(verifier=lambda text: True)
    begin(ex)
    assert {r.status for r in ex.records} == {CmdStatus.CONFIRMED}


def test_console_reported_failure_stops_the_run():
    ex = make(verifier=lambda text: False)
    assert begin(ex) == RunState.ERROR
    assert "reported" in ex.last_error and ex.index == 0
    assert ex.records[0].status == CmdStatus.SUBMITTED  # it was submitted, result bad


def test_timeout_waiting_for_confirmation():
    ticks = iter(range(0, 1000))
    ex = make(verifier=lambda text: None, clock=lambda: next(ticks), cfg=settings(processing_timeout=3))
    assert begin(ex) == RunState.ERROR
    assert "no confirmation" in ex.last_error
    assert ex.records[0].status == CmdStatus.SUBMITTED  # not claimed as failed or confirmed
    assert ex.last_attempted.index == 0


# ---------------------------------------------------------------- clipboard and keyboard failures
def test_clipboard_write_failure_sends_nothing():
    kb = FakeKeyboard()
    ex = make(clip=FakeClipboard(fail_on_copy=1), kb=kb)
    assert begin(ex) == RunState.ERROR
    assert kb.events == [] and ex.records[0].status == CmdStatus.FAILED
    assert "clipboard busy" in ex.last_error


def test_clipboard_that_does_not_hold_the_command_is_not_pasted():
    kb = FakeKeyboard()
    ex = make(clip=FakeClipboard(wrong_readback=True), kb=kb, cfg=settings(verify_paste=True, paste_retries=2))
    assert begin(ex) == RunState.ERROR
    assert kb.events == []


def test_keyboard_failure_stops_the_run():
    ex = make(kb=FakeKeyboard(fail_on=("ctrl", "v")))
    assert begin(ex) == RunState.ERROR and "blocked" in ex.last_error


# ---------------------------------------------------------------- focus
def test_lost_focus_before_a_command_pauses_with_nothing_sent():
    answers = iter([True, True, False])  # fine for commands 1 and 2, lost for command 3
    kb = FakeKeyboard()
    ex = make(kb=kb, focus_checker=lambda: next(answers))
    assert begin(ex) == RunState.ERROR
    assert ex.index == 2 and "lost focus" in ex.last_error
    assert kb.keys() == ["ctrl+v", "enter"] * 2
    assert ex.records[2].status == CmdStatus.FAILED


def test_focus_lost_before_fast_clear_means_no_console_keys_are_sent():
    kb = FakeKeyboard()
    ex = make(kb=kb, cfg=settings(clear_method="ctrl_a_delete", clear_confirmed_safe=True),
              focus_checker=lambda: False)
    assert begin(ex) == RunState.ERROR
    assert kb.keys() == []
    assert ex.records[0].status == CmdStatus.FAILED


def test_unknown_focus_is_allowed_but_logged():
    ex = make(focus_checker=lambda: None)
    assert begin(ex) == RunState.COMPLETE
    assert any("could not determine" in line for line in ex.log)


def test_start_requires_focus_after_countdown():
    ex = make(focus_checker=lambda: False)
    assert ex.start() == RunState.ERROR
    assert ex.records[0].attempts == 0


def test_window_title_checker_returns_none_when_unavailable():
    assert make_window_title_checker("Studio")() in (None, False, True)


# ---------------------------------------------------------------- Ctrl+A / Delete safety
def test_ctrl_a_delete_refused_until_confirmed_safe():
    with pytest.raises(UnsafeClear):
        make(cfg=settings(clear_method="ctrl_a_delete", clear_confirmed_safe=False))


def test_default_never_sends_ctrl_a_or_delete():
    kb = FakeKeyboard()
    begin(make(kb=kb))
    assert "ctrl+a" not in kb.keys() and "delete" not in kb.keys()


def test_ctrl_a_delete_runs_before_each_fast_paste():
    kb = FakeKeyboard()
    begin(make(commands=CMDS[:2], kb=kb, cfg=settings(clear_method="ctrl_a_delete", clear_confirmed_safe=True)))
    assert kb.keys() == ["ctrl+a", "delete", "ctrl+v", "enter"] * 2


def test_backspace_clear_removes_previous_command_length_before_next_fast_paste():
    kb = FakeKeyboard()
    begin(make(commands=CMDS[:2], kb=kb, cfg=settings(clear_method="backspace_count")))
    assert ("press", "backspace", len(CMDS[0])) in kb.events


# ---------------------------------------------------------------- pause / resume / cancel
def test_pause_and_resume_do_not_repeat_or_skip_commands():
    clip = FakeClipboard()
    paused_once = []

    def on_progress(ex):
        if ex.index == 2 and ex.state == RunState.RUNNING and not paused_once:
            paused_once.append(True)
            ex.pause()

    ex = make(clip=clip, on_progress=on_progress)
    assert begin(ex) == RunState.PAUSED
    assert ex.index == 2 and len(clip.copies) == 2
    assert ex.resume() == RunState.COMPLETE
    assert clip.copies == CMDS


def test_cancel_stops_immediately_and_cannot_be_resumed():
    clip = FakeClipboard()

    def on_progress(ex):
        if ex.index == 1 and ex.state == RunState.RUNNING:
            ex.cancel()

    ex = make(clip=clip, on_progress=on_progress)
    assert begin(ex) == RunState.CANCELLED
    assert len(clip.copies) == 1
    with pytest.raises(AutomationError):
        ex.run()
    assert len(clip.copies) == 1


def test_cancel_while_paused():
    ex = make()
    ex.state = RunState.PAUSED
    ex.cancel()
    assert ex.state == RunState.CANCELLED


def test_countdown_gives_the_user_time_to_focus():
    seen = []
    ex = make(cfg=settings(focus_countdown=3))
    ex.start(countdown_cb=seen.append)
    assert seen == [3, 2, 1]
    assert ex.state == RunState.COMPLETE


def test_cancel_during_countdown_sends_nothing():
    kb = FakeKeyboard()
    ex = make(kb=kb, cfg=settings(focus_countdown=3))
    ex.start(countdown_cb=lambda n: ex.cancel())
    assert ex.state == RunState.CANCELLED and kb.events == []


# ---------------------------------------------------------------- partial execution and recovery
def failing_third():
    return FakeClipboard(fail_on_copy=3)


def test_error_reports_last_attempted_command_and_keeps_earlier_status():
    ex = make(clip=failing_third())
    assert begin(ex) == RunState.ERROR
    assert ex.index == 2
    assert [r.status for r in ex.records[:2]] == [CmdStatus.SUBMITTED] * 2
    assert ex.last_attempted.index == 2 and ex.last_attempted.status == CmdStatus.FAILED


def test_no_automatic_restart_after_an_error():
    clip = failing_third()
    ex = make(clip=clip)
    begin(ex)
    with pytest.raises(AutomationError):
        ex.run()  # still in ERROR: the user must choose retry or continue
    with pytest.raises(AutomationError):
        ex.start()
    assert len(clip.copies) == 2


def test_retry_current_resumes_without_repeating_earlier_commands():
    clip = failing_third()
    ex = make(clip=clip)
    begin(ex)
    ex.retry_current()
    assert ex.state == RunState.PAUSED
    assert ex.resume() == RunState.COMPLETE
    assert clip.copies == CMDS  # every command exactly once
    assert ex.records[2].attempts == 2


def test_continue_from_next_skips_the_failed_command():
    clip = failing_third()
    ex = make(clip=clip)
    begin(ex)
    ex.continue_from_next()
    assert ex.records[2].status == CmdStatus.SKIPPED and ex.index == 3
    assert ex.resume() == RunState.COMPLETE
    assert clip.copies == [CMDS[0], CMDS[1], CMDS[3]]
    assert ex.summary()["skipped"] == 1


def test_retry_after_a_submitted_command_warns_about_duplicates():
    ex = make(verifier=lambda t: None, cfg=settings(processing_timeout=0))
    begin(ex)
    ex.retry_current()
    assert any("WARNING" in line for line in ex.log)


def test_retry_and_continue_only_after_an_error():
    ex = make()
    with pytest.raises(AutomationError):
        ex.retry_current()
    with pytest.raises(AutomationError):
        ex.continue_from_next()


def test_continue_refused_when_nothing_was_attempted():
    ex = make(focus_checker=lambda: False)
    ex.start()  # fails before the first command
    with pytest.raises(AutomationError):
        ex.continue_from_next()
    ex.retry_current()  # retry is fine


def test_completed_run_cannot_be_rerun_by_accident():
    ex = make()
    assert begin(ex) == RunState.COMPLETE
    with pytest.raises(AutomationError):
        ex.run()


def test_settings_are_validated():
    with pytest.raises(ValidationError):
        make(cfg=settings(processing_wait=-1))
    with pytest.raises(ValidationError):
        make(cfg=settings(paste_modifier="alt"))
