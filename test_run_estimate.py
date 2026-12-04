import pytest

from config import AutomationSettings
from run_estimate import _simulate, estimate_run_seconds, format_duration


def cmds(n):
    return [f"create 1 part {i} 0 0" for i in range(n)]


def test_extrapolation_matches_a_full_simulation():
    for backend in ("pyautogui", "pydirectinput"):
        s = AutomationSettings(input_backend=backend)
        full = _simulate(cmds(37), s)
        assert estimate_run_seconds(cmds(37), s, include_countdown=False) == pytest.approx(full)


def test_hand_computed_total_for_one_command():
    s = AutomationSettings(
        input_backend="pydirectinput", key_hold=0.1, modifier_hold=0.2, clip_settle=0.0, paste_delay=0.5,
        processing_wait=1.0, delay_between_commands=0.0, verify_paste=False, clear_method="ctrl_a_delete",
    )
    # Ctrl+A (0.5), wait, Delete (0.1), wait, Ctrl+V (0.5), wait, Enter (0.1), processing (1.0).
    assert estimate_run_seconds(["a"], s, include_countdown=False) == pytest.approx(3.7)


def test_verification_costs_time_and_delay_between_commands_is_counted():
    base = AutomationSettings(verify_paste=False, delay_between_commands=0.0)
    slow = AutomationSettings(verify_paste=True, delay_between_commands=0.0)
    gap = AutomationSettings(verify_paste=False, delay_between_commands=0.5)
    t = lambda s: estimate_run_seconds(cmds(10), s, include_countdown=False)
    assert t(slow) > t(base)
    assert t(gap) - t(base) == pytest.approx(9 * 0.5)  # no gap after the last command


def test_pyautogui_is_slower_than_pydirectinput():
    a = estimate_run_seconds(cmds(5), AutomationSettings(input_backend="pyautogui"))
    b = estimate_run_seconds(cmds(5), AutomationSettings(input_backend="pydirectinput"))
    assert a > b


def test_countdown_and_empty():
    s = AutomationSettings(focus_countdown=3)
    assert estimate_run_seconds([], s) == 0.0
    assert estimate_run_seconds(cmds(3), s) - estimate_run_seconds(cmds(3), s, include_countdown=False) == pytest.approx(3)


def test_scales_linearly_with_the_command_count():
    s = AutomationSettings()
    t = lambda n: estimate_run_seconds(cmds(n), s, include_countdown=False)
    assert t(1000) == pytest.approx(t(100) * 10, rel=0.02)


def test_format_duration():
    assert format_duration(0) == "0 s"
    assert format_duration(45.4) == "45 s"
    assert format_duration(200) == "3 min 20 s"
    assert format_duration(3900) == "1 h 05 min"
