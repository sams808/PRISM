"""The release chain agrees with itself: one version source (APP_VERSION of core/qt_help.py), the same four asset names
in every workflow and script, the same one-line macOS install everywhere it is printed, the same minimum macOS, the
PySide6 releases kept out of every build, and the workflows shaped the way the release procedure needs (tests as two
sequential pytest runs, frozen self-tests with a time limit, a draft release that is never published by a workflow).

Pure Python: no Qt, no PyInstaller run, no network. The Mach-O reader is checked on synthetic headers.
"""
from __future__ import annotations

import ast
import os
import plistlib
import re
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packaging"
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(PKG))
import macos_minos  # noqa: E402
import release_notes  # noqa: E402
import specutil  # noqa: E402

ARCHES = ("arm64", "x86_64")
VERSION_LITERAL = re.compile(r"(?<![\d.])\d+\.\d+\.\d+(?![\d.])")


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _app_version_by_ast() -> str:
    """APP_VERSION of core/qt_help.py read another way than specutil's regular expression."""
    tree = ast.parse(_text(ROOT / "core" / "qt_help.py"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "APP_VERSION" for t in node.targets):
            return node.value.value
    raise AssertionError("no APP_VERSION assignment in core/qt_help.py")


VERSION = _app_version_by_ast()


# ----------------------------------------------------------------------------- one version source
def test_specutil_reads_app_version():
    assert specutil.version() == VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION), VERSION
    assert specutil.version_tuple("2.10.3") == (2, 10, 3, 0) and specutil.version_tuple("2.0.1rc1") == (2, 0, 1, 0)
    assert specutil.dotted4() == VERSION + ".0"


def test_release_notes_file_exists_for_the_version():
    assert release_notes.notes_path(VERSION).is_file(), f"write docs/RELEASE_NOTES_v{VERSION}.md"


def test_packaging_and_workflows_carry_no_version_literal():
    found = []
    files = [p for p in sorted(PKG.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
    files += sorted(WORKFLOWS.glob("*.yml")) + [ROOT / "build_exe.bat"]
    for p in files:
        if p.name in ("constraints.txt", "INSTALL.txt"):
            continue            # constraints.txt pins third-party versions; INSTALL.txt is user prose
        text = p.read_text(encoding="utf-8", errors="replace")
        assert VERSION not in text, f"{p.name} names the version {VERSION}"
        found += [f"{p.name}: {m}" for m in VERSION_LITERAL.findall(text) if m not in specutil.BAD_PYSIDE6]
    assert not found, found


def test_windows_version_strings():
    s = specutil.version_strings("PRISM.exe")
    assert s["FileVersion"] == s["ProductVersion"] == VERSION + ".0"
    assert s["ProductName"] == "PRISM" and s["OriginalFilename"] == "PRISM.exe" and s["FileDescription"]
    assert "NOME" in s["LegalCopyright"] and "MIT" in s["LegalCopyright"]


def test_version_info_carries_the_version():
    pytest.importorskip("PyInstaller")
    vi = specutil.version_info("PRISM.exe")
    nums = specutil.version_tuple()
    assert vi.ffi.fileVersionMS == (nums[0] << 16) | nums[1] and vi.ffi.fileVersionLS == (nums[2] << 16) | nums[3]
    assert f"'{VERSION}.0'" in str(vi) and "PRISM.exe" in str(vi)


def test_plist():
    pl = specutil.plist()
    assert pl["CFBundleShortVersionString"] == VERSION == pl["CFBundleVersion"]
    assert pl["CFBundleIdentifier"] == "edu.wsu.nome.prism" == specutil.BUNDLE_ID
    assert pl["CFBundleName"] == "PRISM" and pl["NSHighResolutionCapable"] is True
    assert pl["LSMinimumSystemVersion"] == _text(PKG / "min_macos.txt").strip()
    assert plistlib.loads(plistlib.dumps(pl)) == pl                    # serialisable as an Info.plist


def test_stamp_names_python_and_the_pins():
    assert re.fullmatch(r"py\d+\.\d+\.\d+ [0-9a-f]{16}", specutil.stamp())
    for rel in specutil.STAMP_FILES:
        assert (ROOT / rel).is_file(), rel


# ----------------------------------------------------------------------------- asset names
def _normalised(text: str, version_var: str, arch_var: str | None = None) -> str:
    text = text.replace(version_var, "{v}")
    return text if arch_var is None else text.replace(arch_var, "{arch}")


def test_asset_names_are_the_four_files():
    names = release_notes.asset_names("1.2.3")
    assert names == ["PRISM-1.2.3-windows-x64-setup.exe", "PRISM-1.2.3-windows-x64.zip",
                     "PRISM-1.2.3-macos-arm64.dmg", "PRISM-1.2.3-macos-x86_64.dmg"]


def test_release_workflow_names_every_asset():
    text = _normalised(_text(WORKFLOWS / "release.yml"), "$VER")
    for a in release_notes.ASSETS:
        assert a in text, a


def test_ci_builds_every_asset():
    text = _normalised(_text(WORKFLOWS / "ci.yml"), "${{ steps.v.outputs.version }}", "${{ matrix.arch }}")
    for a in release_notes.ASSETS:
        assert a.replace("macos-arm64", "macos-{arch}").replace("macos-x86_64", "macos-{arch}") in text, a
    build_mac = _workflow("ci.yml")["jobs"]["build-macos"]["strategy"]["matrix"]["include"]
    assert {m["arch"] for m in build_mac} == set(ARCHES)


def test_install_mac_downloads_the_release_disk_image():
    text = _text(PKG / "install_mac.sh")
    assert 'DMG_NAME="PRISM-$VERSION-macos-$ARCH.dmg"' in text
    assert 'ARCH="arm64"' in text and 'ARCH="x86_64"' in text
    assert 'BASE="https://github.com/$REPO/releases/download/v$VERSION"' in text and 'REPO="sams808/PRISM"' in text
    assert "SHA256SUMS.txt" in text and "shasum -a 256" in text


def test_local_build_scripts_name_the_same_files():
    bat = _normalised(_text(ROOT / "build_exe.bat"), "%VER%")
    assert "PRISM-{v}-windows-x64-setup.exe" in bat and "PRISM-{v}-windows-x64.zip" in bat
    iss = _text(PKG / "prism.iss")
    assert "OutputBaseFilename={#MyAppName}-{#MyAppVersion}-windows-x64-setup" in iss
    assert '#define MyAppName "PRISM"' in iss
    mac = _normalised(_text(PKG / "build_mac.sh"), "$VERSION", "$ARCH")
    assert "PRISM-{v}-macos-{arch}.dmg" in mac and 'ARCH="$(uname -m)"' in _text(PKG / "build_mac.sh")


# ----------------------------------------------------------------------------- the one-line macOS install
ONE_LINER = "curl -fsSL https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh | bash"


def test_one_liner_is_the_same_everywhere():
    assert release_notes.INSTALL_MAC_LINE == ONE_LINER
    url = release_notes.INSTALL_MAC_URL
    for p in (PKG / "install_mac.sh", PKG / "macos_first_launch.txt"):
        assert ONE_LINER in _text(p), p.name
    for p in (ROOT / "README.md", PKG / "INSTALL.txt"):
        assert url in _text(p), f"{p.name} does not give the macOS install line ({url})"
    assert ONE_LINER in release_notes.notes("1.2.3", "Notes.\n", "14.0")


def test_install_mac_options_and_safety():
    text = _text(PKG / "install_mac.sh")
    for var in ("PRISM_VERSION", "PRISM_INSTALL_DIR", "PRISM_NO_OPEN", "PRISM_SELFTEST"):
        assert f"#   {var}=" in text, f"{var} is not documented in the header"
        assert "${" + var + ":-" in text, f"{var} is not read"
    assert text.startswith("#!/bin/bash\n") and "set -eu" in text
    assert "xattr -dr com.apple.quarantine" in text and "codesign --verify --deep --strict" in text
    assert "hdiutil attach -readonly" in text and "pgrep -x PRISM" in text
    assert "--distcheck" in text and "sysctl -n hw.optional.arm64" in text
    for p in PKG.glob("*.sh"):
        assert b"\r\n" not in p.read_bytes(), f"{p.name} has CRLF line ends (bash on macOS breaks on them)"
    assert re.search(r"^\*\.sh\s+text\s+eol=lf", _text(ROOT / ".gitattributes"), re.M)


def test_mac_install_workflow_runs_the_one_line():
    wf = _workflow("mac-install.yml")
    on = _on(wf)
    assert on["release"] == {"types": ["published"]} and "workflow_dispatch" in on
    text = _text(WORKFLOWS / "mac-install.yml")
    assert "/packaging/install_mac.sh" in text and "| PRISM_NO_OPEN=1 PRISM_SELFTEST=1 bash" in text
    assert 'PRISM_INSTALL_DIR="$HOME/Applications"' in text
    runners = {m["runner"] for m in wf["jobs"]["install"]["strategy"]["matrix"]["include"]}
    assert {"macos-15", "macos-15-intel"} <= runners


# ----------------------------------------------------------------------------- minimum macOS
def test_minimum_macos_is_the_same_everywhere():
    floor = specutil.min_macos()
    major = floor.split(".")[0]
    assert re.search(rf"^MIN_MACOS={major}$", _text(PKG / "install_mac.sh"), re.M)
    assert "@MIN_MACOS@" in _text(PKG / "macos_first_launch.txt")
    assert f"macOS {floor} or later" in release_notes.notes("1.2.3", "Notes.\n", floor)
    assert "min_macos.txt" in _text(PKG / "make_dmg.sh")
    assert 'macos_minos.py "$APP" --check packaging/min_macos.txt --arch "$ARCH"' in _text(PKG / "build_mac.sh")


def _macho(minos, cpu=0x0100000C, old_style=False) -> bytes:
    """A minimal 64-bit Mach-O header with one version load command (LC_BUILD_VERSION, or LC_VERSION_MIN_MACOSX)."""
    def enc(v):
        return (v[0] << 16) | (v[1] << 8) | v[2]
    cmds = b""
    if minos is not None:
        if old_style:
            cmds = struct.pack("<IIII", 0x24, 16, enc(minos), enc((14, 0, 0)))
        else:
            cmds = struct.pack("<IIIIII", 0x32, 24, 1, enc(minos), enc((15, 2, 0)), 0)
    body = struct.pack("<II", 0x19, 8) + cmds                       # an LC_SEGMENT_64 stub before it
    hdr = struct.pack("<IiiIIIII", 0xFEEDFACF, cpu, 0, 6, 2 if minos is not None else 1, len(body), 0, 0)
    return hdr + body + b"\x00" * 64


def test_macos_minos_parses_synthetic_headers():
    assert macos_minos.parse(_macho((15, 0, 0))) == [{"arch": "arm64", "minos": (15, 0, 0), "sdk": (15, 2, 0)}]
    assert macos_minos.parse(_macho((26, 0, 0), cpu=0x01000007))[0]["minos"] == (26, 0, 0)
    assert macos_minos.parse(_macho((10, 13, 0), old_style=True))[0]["minos"] == (10, 13, 0)
    assert macos_minos.parse(_macho(None))[0]["minos"] is None
    assert macos_minos.parse(b"not a binary at all") == []
    a, b = _macho((11, 0, 0), cpu=0x01000007), _macho((14, 0, 0))     # universal: an x86_64 and an arm64 slice
    off_a, off_b = 4096, 8192
    fat = struct.pack(">II", 0xCAFEBABE, 2) + struct.pack(">iiIII", 0x01000007, 3, off_a, len(a), 12) \
        + struct.pack(">iiIII", 0x0100000C, 0, off_b, len(b), 14)
    fat = fat.ljust(off_a, b"\0") + a
    fat = fat.ljust(off_b, b"\0") + b
    assert [(g["arch"], g["minos"]) for g in macos_minos.parse(fat)] == [("x86_64", (11, 0, 0)), ("arm64", (14, 0, 0))]


def test_macos_minos_checks_the_declared_floor(tmp_path, capsys):
    floor = tuple(int(x) for x in specutil.min_macos().split(".")) + (0,)
    app = tmp_path / "PRISM.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "MacOS" / "PRISM").write_bytes(_macho((11, 0, 0)))
    (app / "Contents" / "Frameworks" / "QtCore").write_bytes(_macho(floor))
    (app / "Contents" / "Frameworks" / "readme.txt").write_text("text, not Mach-O", encoding="utf-8")
    res = macos_minos.scan(app)
    assert res["highest"] == floor and res["by"] == [str(Path("Contents/Frameworks/QtCore"))]
    assert macos_minos.main([str(app), "--check", str(PKG / "min_macos.txt"), "--arch", "arm64"]) == 0
    assert macos_minos.main([str(app), "--arch", "x86_64"]) == 1
    (app / "Contents" / "Frameworks" / "QtGui").write_bytes(_macho((26, 0, 0)))     # a PySide6 6.12 wheel would
    assert macos_minos.main([str(app), "--check", str(PKG / "min_macos.txt")]) == 1
    assert "but declares" in capsys.readouterr().out


# ----------------------------------------------------------------------------- PySide6 and build pins
def _constraints() -> dict[str, str]:
    out = {}
    for line in _text(PKG / "constraints.txt").splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, spec = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)", line).groups()
            out[name.lower()] = spec.replace(" ", "")
    return out


def test_constraints_keep_the_crashing_pyside6_out():
    c = _constraints()
    excluded = ",".join(f"!={v}" for v in specutil.BAD_PYSIDE6)
    for name in ("pyside6", "pyside6-essentials", "pyside6-addons", "shiboken6"):
        assert c.get(name) == excluded, (name, c.get(name))
    assert set(specutil.BAD_PYSIDE6) == {"6.12.0", "6.12.1"}
    assert c["pyinstaller"].startswith("==")
    pin = re.search(r"^PySide6==(\S+)", _text(ROOT / "requirements-qt.txt"), re.M)
    assert pin and pin.group(1) not in specutil.BAD_PYSIDE6


def test_check_pyside6_refuses_the_bad_releases(monkeypatch):
    for bad in specutil.BAD_PYSIDE6:
        monkeypatch.setattr(specutil, "installed_pyside6", lambda bad=bad: bad)
        with pytest.raises(SystemExit):
            specutil.check_pyside6()
    monkeypatch.setattr(specutil, "installed_pyside6", lambda: "6.9.1")
    assert specutil.check_pyside6() == "6.9.1"


def test_every_install_in_ci_takes_the_constraints():
    for name in ("ci.yml",):
        for line in _text(WORKFLOWS / name).splitlines():
            if "pip install -r" in line:
                assert "-c packaging/constraints.txt" in line, line
    assert '-c "$ROOT/packaging/constraints.txt"' in _text(PKG / "build_mac.sh")


# ----------------------------------------------------------------------------- the spec and the local build
def test_spec_is_shared_and_tracked():
    spec = _text(PKG / "prism.spec")
    assert "specutil.version()" in spec and "specutil.check_pyside6()" in spec
    assert "bundle_identifier=specutil.BUNDLE_ID" in spec and 'name="PRISM.app"' in spec
    assert "specutil.make_icns(" in spec and "prism.ico" in spec
    for mod in ("larch", "glasspy", "torch", "transformers", "PyQt5", "lightning", "pytest"):
        assert f'"{mod}"' in spec, mod
    for hook in ('collect_submodules("numpy")', 'collect_data_files("xraydb")', 'collect_submodules("h5py")'):
        assert hook in spec, hook
    assert "!packaging/prism.spec" in _text(ROOT / ".gitignore").splitlines()       # *.spec is ignored otherwise
    bat = _text(ROOT / "build_exe.bat")
    assert "packaging\\prism.spec" in bat and "packaging\\specutil.py version" in bat and "--distcheck" in bat
    assert "/DMyAppVersion=%VER%" in bat
    assert b"\r\n" in (ROOT / "build_exe.bat").read_bytes()                        # cmd.exe wants CRLF
    iss = _text(PKG / "prism.iss")
    assert "#error" in iss[iss.index("#ifndef MyAppVersion"):iss.index("#endif")]


# ----------------------------------------------------------------------------- release notes
def test_release_notes_add_downloads_and_install():
    text = release_notes.notes("1.2.3", "PRISM 1.2.3: what changed.\n", "14.0")
    assert text.startswith("PRISM 1.2.3: what changed.")
    for a in release_notes.asset_names("1.2.3"):
        assert f"`{a}`" in text, a
    assert "macOS 14.0 or later" in text and "Open Anyway" in text and "More info > Run anyway" in text
    assert "SHA256SUMS.txt" in text and "xattr -dr com.apple.quarantine /Applications/PRISM.app" in text
    with pytest.raises(SystemExit):
        release_notes.notes("1.2.3", "  \n", "14.0")
    with pytest.raises(SystemExit):
        release_notes.main(["999.0.0"])                                           # no such notes file
    real = release_notes.notes(VERSION, _text(release_notes.notes_path(VERSION)), specutil.min_macos())
    assert real.startswith(_text(release_notes.notes_path(VERSION)).rstrip()[:40])


# ----------------------------------------------------------------------------- workflows
def _workflow(name: str) -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(_text(WORKFLOWS / name))


def _on(wf: dict) -> dict:
    return wf.get("on", wf.get(True))                   # YAML 1.1 reads the key 'on' as True


def _runs(job: dict) -> list[str]:
    return [s.get("run", "") for s in job.get("steps", [])]


def test_ci_triggers_and_callable():
    on = _on(_workflow("ci.yml"))
    assert set(on) >= {"push", "pull_request", "workflow_dispatch", "workflow_call"}
    assert on["push"]["branches"] == ["main", "ci-*"] and "tags" not in on["push"]    # tags go through release.yml
    assert on["pull_request"]["branches"] == ["main"]


def test_ci_tests_run_as_two_sequential_pytest_invocations():
    jobs = _workflow("ci.yml")["jobs"]
    tests = jobs["tests"]
    assert set(tests["strategy"]["matrix"]["os"]) >= {"ubuntu-24.04", "windows-latest", "macos-15"}
    py = [s["with"]["python-version"] for s in tests["steps"] if "setup-python" in s.get("uses", "")]
    assert py == ["3.11"]
    pytest_runs = [r for r in _runs(tests) if "pytest" in r]
    assert len(pytest_runs) == 2, pytest_runs                       # two steps: run one after the other, never together
    assert "--ignore=tests/saxs" in pytest_runs[0] and "tests/saxs" in pytest_runs[1]
    assert "--ignore" not in pytest_runs[1] and "-n " not in " ".join(pytest_runs) and "xdist" not in " ".join(pytest_runs)
    uses = [s.get("uses", "") for s in tests["steps"]]
    assert any(u.startswith("tlambert03/setup-qt-libs") for u in uses)
    assert any("xvfb" in r for r in _runs(tests)) and all("xvfb-run -a" in r for r in pytest_runs)
    lint = "\n".join(_runs(jobs["lint"]))
    assert "ruff check --select F,E9" in lint


def test_ci_frozen_builds_self_test_with_a_time_limit():
    wf = _workflow("ci.yml")
    jobs = wf["jobs"]
    assert set(jobs) >= {"lint", "tests", "build-windows", "build-macos", "test-macos"}
    for name, job in jobs.items():
        assert job.get("timeout-minutes"), name
        for step in job.get("steps", []):
            run = step.get("run", "")
            if "--distcheck" in run or "open -W" in run:
                assert step.get("timeout-minutes", 99) <= 10, (name, step.get("name"))
    for name in ("build-windows", "build-macos"):
        text = "\n".join(_runs(jobs[name]))
        assert "packaging/prism.spec" in text and "--distcheck" in text, name
        assert "specutil.py version" in text, name
    assert "Start-Process" in "\n".join(_runs(jobs["build-windows"]))       # a windowed exe: wait for its exit code
    mac = "\n".join(_runs(jobs["build-macos"]))
    assert "codesign --force --deep --sign -" in mac and "macos_minos.py" in mac and "make_dmg.sh" in mac
    assert "open -W -n dist/PRISM.app --args --distcheck" in mac


def test_distcheck_log_path_matches_the_app(monkeypatch):
    """CI, the build script, the installer and the first-launch note read the self-test log where qt_main writes it
    in the frozen macOS app."""
    import qt_main
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert qt_main._cli_log_dir() == os.path.join(os.path.expanduser("~"), "Library", "Logs", "PRISM")
    monkeypatch.setattr(sys, "platform", "win32")
    assert qt_main._cli_log_dir() == os.path.dirname(os.path.abspath(sys.argv[0]))     # next to PRISM.exe
    for p in (WORKFLOWS / "ci.yml", WORKFLOWS / "mac-install.yml", PKG / "build_mac.sh"):
        assert "$HOME/Library/Logs/PRISM/prism_distcheck.log" in _text(p), p.name
    for p in (PKG / "install_mac.sh", PKG / "macos_first_launch.txt"):
        assert "~/Library/Logs/PRISM/prism_distcheck.log" in _text(p), p.name


def test_frozen_mac_app_uses_the_system_certificates(monkeypatch):
    import qt_main
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(qt_main.os.path, "isfile", lambda p: p == "/etc/ssl/cert.pem")
    qt_main._use_macos_system_certificates()
    assert os.environ.get("SSL_CERT_FILE") == "/etc/ssl/cert.pem"
    monkeypatch.setenv("SSL_CERT_FILE", "/chosen/by/the/user.pem")
    qt_main._use_macos_system_certificates()
    assert os.environ["SSL_CERT_FILE"] == "/chosen/by/the/user.pem"


def test_release_workflow():
    wf = _workflow("release.yml")
    assert _on(wf) == {"push": {"tags": ["v*"]}}
    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    check = "\n".join(_runs(jobs["check-tag"]))
    assert '"$GITHUB_REF_NAME" != "v$VER"' in check and "specutil.py version" in check
    assert 'docs/RELEASE_NOTES_v$VER.md' in check and "release_notes.py" in check
    assert jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
    pub = jobs["publish"]
    assert pub["permissions"] == {"contents": "write"} and set(pub["needs"]) == {"check-tag", "ci"}
    dl = next(s for s in pub["steps"] if "download-artifact" in s.get("uses", ""))
    assert dl["with"]["pattern"] == "PRISM-*" and dl["with"]["merge-multiple"] is True
    run = "\n".join(_runs(pub))
    create = next(line for line in run.splitlines() if "gh release create" in line)
    assert "--draft" in create and "--verify-tag" in create and "--notes-file notes.md" in create
    assert "gh release upload" in run and "--clobber" in run and "isDraft" in run
    assert "--draft=false" not in run and "gh release edit" not in run.replace('gh release edit "$TAG" --draft', "")
    assert "sha256sum PRISM-*" in run and "SHA256SUMS.txt" in run


def test_artifact_names_feed_the_release():
    """release.yml downloads the artifacts named PRISM-*: exactly the installers, never a log."""
    wf = _workflow("ci.yml")
    names = []
    for job in wf["jobs"].values():
        for s in job.get("steps", []):
            if "upload-artifact" in s.get("uses", ""):
                names.append(s["with"]["name"])
    release_artifacts = sorted(n for n in names if n.startswith("PRISM-"))
    assert release_artifacts == ["PRISM-macos-${{ matrix.arch }}", "PRISM-windows"], release_artifacts


def test_no_workflow_uses_node20_actions():
    for p in WORKFLOWS.glob("*.yml"):
        for action, major in re.findall(r"actions/([a-z-]+)@v(\d+)", _text(p)):
            floor = {"checkout": 5, "setup-python": 6, "upload-artifact": 6, "download-artifact": 7}[action]
            assert int(major) >= floor, (p.name, action, major)
