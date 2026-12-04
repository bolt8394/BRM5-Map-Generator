import json

from save_command import DEFAULT, load, save, with_final


def test_default_save_command_is_empty(tmp_path):
    assert DEFAULT == ""
    assert load(str(tmp_path / "missing.json")) == ""


def test_legacy_hardcoded_world_save_is_migrated_to_empty(tmp_path):
    path = tmp_path / "save_command.json"
    path.write_text(json.dumps({"final_command": "file save Art"}), encoding="utf-8")
    assert load(str(path)) == ""


def test_custom_save_world_command_is_preserved(tmp_path):
    path = tmp_path / "save_command.json"
    path.write_text(json.dumps({"final_command": "file save MyWorld"}), encoding="utf-8")
    assert load(str(path)) == "file save MyWorld"


def test_blank_command_does_not_append_any_command():
    assert with_final(["create 1 part 0 0 0"], "") == ["create 1 part 0 0 0"]
    assert with_final([], "file save MyWorld") == []


def test_custom_command_is_appended_once():
    commands = ["create 1 part 0 0 0", "size 1 % 1 1 1"]
    assert with_final(commands, "  file   save   MyWorld ") == commands + ["file save MyWorld"]


def test_saving_blank_disables_final_command(tmp_path):
    path = tmp_path / "save_command.json"
    assert save("", str(path))
    assert load(str(path)) == ""
