"""Where saved fit models live, and that the move there cannot lose one.

From source they stay in the repository's param_models/. A packaged app keeps
them in a per-user folder: "next to the code" is inside the application
(_internal\\ on Windows, wiped by every upgrade; PRISM.app on macOS, signed
and possibly read-only), so models saved there were lost at each update.

Models found at the old place are copied out ONCE. The copy never overwrites,
never leaves a half-written file under a model's name, and when it cannot be
completed the app keeps using the old folder (where every model still is) and
says why, instead of showing a list with models missing.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

import processing.qt_fit_params as fp


def _point_home_at(monkeypatch, folder):
    monkeypatch.setenv("USERPROFILE", str(folder))   # Windows
    monkeypatch.setenv("HOME", str(folder))          # macOS, Linux
    assert os.path.expanduser("~") == str(folder)


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    """A stand-in for a packaged app: its code folder, an empty home, frozen."""
    home = tmp_path / "home"
    home.mkdir()
    _point_home_at(monkeypatch, home)
    app_code = tmp_path / "app" / "_internal"
    (app_code / "processing").mkdir(parents=True)
    monkeypatch.setattr(fp, "__file__", str(app_code / "processing" / "qt_fit_params.py"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(fp, "_reported", set())
    return {"home": home, "legacy": app_code / "param_models",
            "user": home / ".prism" / "param_models"}


def _write(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model), encoding="utf-8")


def test_from_source_models_stay_in_the_repository(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(fp.__file__)))
    assert fp._default_model_dir() == os.path.join(repo_root, "param_models")


def test_a_packaged_app_uses_a_per_user_folder_and_brings_old_models(packaged):
    _write(packaged["legacy"] / "old.json", [{"shape": "G"}])
    (packaged["legacy"] / "notes.txt").write_text("not a model", encoding="utf-8")

    user_dir = fp._default_model_dir()
    assert user_dir == str(packaged["user"])
    assert os.path.commonpath([user_dir, str(packaged["legacy"].parent)]) != str(packaged["legacy"].parent)
    assert fp.list_model_names() == ["old"]
    assert fp.load_model("old") == [{"shape": "G"}]
    assert not (packaged["user"] / "notes.txt").exists()
    # byte for byte: the file's own content is the reference
    assert (packaged["user"] / "old.json").read_bytes() == (packaged["legacy"] / "old.json").read_bytes()


def test_the_copy_is_made_once(packaged):
    """A model edited or deleted after the copy must not come back."""
    _write(packaged["legacy"] / "old.json", [{"shape": "G"}])
    _write(packaged["legacy"] / "gone.json", [{"shape": "GL"}])
    assert fp._default_model_dir() == str(packaged["user"])
    _write(packaged["user"] / "old.json", [{"shape": "V"}])      # edited since
    (packaged["user"] / "gone.json").unlink()                    # deleted since
    assert fp._default_model_dir() == str(packaged["user"])
    assert fp.list_model_names() == ["old"]
    assert fp.load_model("old") == [{"shape": "V"}]


def test_a_model_of_the_same_name_with_other_content_is_kept_beside_it(packaged):
    """The per-user folder already holds "old" (put there by the installer
    from another copy of PRISM): neither version is overwritten or dropped."""
    _write(packaged["legacy"] / "old.json", [{"shape": "G"}])
    _write(packaged["user"] / "old.json", [{"shape": "V"}])
    assert fp._default_model_dir() == str(packaged["user"])
    assert fp.list_model_names() == ["old", "old (2)"]
    assert fp.load_model("old") == [{"shape": "V"}]
    assert fp.load_model("old (2)") == [{"shape": "G"}]


def test_an_identical_model_already_there_is_not_duplicated(packaged):
    _write(packaged["legacy"] / "old.json", [{"shape": "G"}])
    _write(packaged["user"] / "old.json", [{"shape": "G"}])
    assert fp._default_model_dir() == str(packaged["user"])
    assert fp.list_model_names() == ["old"]


def test_a_failed_copy_keeps_the_old_folder_in_use_and_says_so(packaged, monkeypatch, capsys):
    """One model cannot be copied (disk full, file locked): no model may
    disappear from the list, no half-written file may stand under a model's
    name, and the reason is printed once."""
    _write(packaged["legacy"] / "a.json", [{"shape": "G"}])
    _write(packaged["legacy"] / "b.json", [{"shape": "GL"}])
    real_copy = shutil.copy2
    written_to = []

    def copy_that_fails_on_b(src, dst, *args, **kwargs):
        written_to.append(os.path.basename(dst))
        if os.path.basename(src) == "b.json":
            with open(dst, "wb") as fh:          # a truncated copy, then the error
                fh.write(b"[{")
            raise OSError("disk full")
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", copy_that_fails_on_b)
    assert fp._default_model_dir() == str(packaged["legacy"])
    assert fp.list_model_names() == ["a", "b"]                  # all of them, from the old folder
    assert fp.load_model("b") == [{"shape": "GL"}]
    left = sorted(p.name for p in packaged["user"].iterdir())
    assert left == ["a.json"]                                   # no b.json, no b.json.part
    # nothing is ever written under a model's own name: a copy cut short by a
    # crash must not be listed, and loaded, as a model
    # (the copy of b is tried again at each call until it succeeds)
    assert written_to[:2] == ["a.json.part", "b.json.part"]
    assert set(written_to) == {"a.json.part", "b.json.part"}
    out = capsys.readouterr().out
    assert "1 saved fit model(s) could not be copied" in out and "b.json" in out and "disk full" in out
    fp._default_model_dir()
    assert capsys.readouterr().out == ""                        # said once, not at every call

    # the cause goes away: the next call completes the copy
    monkeypatch.setattr(shutil, "copy2", real_copy)
    assert fp._default_model_dir() == str(packaged["user"])
    assert fp.list_model_names() == ["a", "b"]
    assert (packaged["user"] / "b.json").read_bytes() == (packaged["legacy"] / "b.json").read_bytes()


def test_a_per_user_folder_that_cannot_be_made_does_not_hide_the_models(packaged, capsys):
    _write(packaged["legacy"] / "old.json", [{"shape": "G"}])
    packaged["user"].parent.mkdir(parents=True)
    packaged["user"].write_text("a file stands where the folder must go", encoding="utf-8")
    assert fp._default_model_dir() == str(packaged["legacy"])
    assert fp.list_model_names() == ["old"]
    assert "could not be copied" in capsys.readouterr().out


def test_a_packaged_app_starts_without_any_old_folder(packaged):
    assert fp._default_model_dir() == str(packaged["user"])
    assert fp.list_model_names() == []          # no folder yet: an empty list, not an error


def test_an_extension_in_capitals_is_normalised(packaged):
    """"X.JSON" is listed as "X" and loaded as "X.json": on a case-sensitive
    disk the copy must carry the lower-case extension."""
    _write(packaged["legacy"] / "X.JSON", [{"shape": "EMG"}])
    assert fp._default_model_dir() == str(packaged["user"])
    assert sorted(p.name for p in packaged["user"].iterdir() if not p.name.startswith(".")) == ["X.json"]
    assert fp.load_model("X") == [{"shape": "EMG"}]
