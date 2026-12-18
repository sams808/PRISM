"""One source for the version and the metadata of the frozen app, used by packaging/prism.spec, the build scripts, CI
and the tests. Pure Python: importable without PyInstaller (only version_info() needs it), without Qt, and without
importing PRISM itself.

    python packaging/specutil.py version        # APP_VERSION, read from core/qt_help.py (the file is never imported)
    python packaging/specutil.py min-macos      # packaging/min_macos.txt
    python packaging/specutil.py stamp          # Python x.y.z + hash of the requirement and constraint files
    python packaging/specutil.py plist          # the Info.plist dict of PRISM.app, as JSON
    python packaging/specutil.py check-pyside6  # exit 1 when the installed PySide6 is a version known to crash

The version is never written anywhere in packaging/ or .github/: the spec, the Inno Setup script (/DMyAppVersion), the
disk image, the release workflow and the release notes all ask this module.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PRODUCT = "PRISM"
COMPANY = "NOME group, Washington State University"
DESCRIPTION = "PRISM - Platform for Research In Spectroscopy & Materials"
COPYRIGHT = "Copyright (c) 2026 NOME Group, Washington State University. MIT License"
BUNDLE_ID = "edu.wsu.nome.prism"
PYTHON = (3, 11)                         # the Python of every frozen build (build scripts, CI)
VERSION_FILE = Path("core") / "qt_help.py"
VERSION_RE = re.compile(r"""^APP_VERSION\s*=\s*["']([^"']+)["']""", re.M)
# PySide6 releases that must never be bundled: 6.12.0 loses a reference to True at every Signal.emit on Linux with
# Python 3.11 (the interpreter dies after enough signals), 6.12.1 draws spin-box text with a wrong inset. The same list
# is excluded in packaging/constraints.txt (tests/test_release.py checks both agree).
BAD_PYSIDE6 = ("6.12.0", "6.12.1")
# the files a build environment is made from (build_mac.sh recreates .venv-build when their hash changes)
STAMP_FILES = ("requirements.txt", "requirements-qt.txt", "packaging/constraints.txt")


def version(root: Path = ROOT) -> str:
    """APP_VERSION from core/qt_help.py, read with a regular expression (the module imports Qt helpers, so it is never
    imported here)."""
    text = (Path(root) / VERSION_FILE).read_text(encoding="utf-8")
    m = VERSION_RE.search(text)
    if not m:
        raise SystemExit(f"no APP_VERSION = \"x.y.z\" line in {VERSION_FILE.as_posix()}")
    return m.group(1)


def version_tuple(v: str | None = None) -> tuple[int, int, int, int]:
    """'x.y.z' -> (x, y, z, 0); a pre-release suffix after z is dropped ('x.y.zrc1' -> (x, y, z, 0))."""
    v = version() if v is None else v
    nums = []
    for part in v.split(".")[:3]:
        m = re.match(r"\d+", part)
        nums.append(int(m.group(0)) if m else 0)
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2], 0)


def dotted4(v: str | None = None) -> str:
    return ".".join(str(n) for n in version_tuple(v))


def min_macos(root: Path = ROOT) -> str:
    """The minimum macOS of PRISM.app, packaging/min_macos.txt (checked against every binary by macos_minos.py)."""
    text = (Path(root) / "packaging" / "min_macos.txt").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+", text):
        raise SystemExit(f"packaging/min_macos.txt must hold 'major.minor', not {text!r}")
    return text


def version_strings(exe_name: str = "PRISM.exe", v: str | None = None) -> dict[str, str]:
    """The StringFileInfo of the Windows version resource."""
    d4 = dotted4(v)
    return {
        "CompanyName": COMPANY,
        "FileDescription": DESCRIPTION,
        "FileVersion": d4,
        "InternalName": Path(exe_name).stem,
        "LegalCopyright": COPYRIGHT,
        "OriginalFilename": exe_name,
        "ProductName": PRODUCT,
        "ProductVersion": d4,
    }


def version_info(exe_name: str = "PRISM.exe", v: str | None = None):
    """PyInstaller's VSVersionInfo for EXE(version=...): FileVersion and ProductVersion x.y.z.0."""
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    nums = version_tuple(v)
    strings = version_strings(exe_name, v)
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0),
        kids=[StringFileInfo([StringTable("040904B0", [StringStruct(k, val) for k, val in strings.items()])]),
              VarFileInfo([VarStruct("Translation", [1033, 1200])])])


def plist(v: str | None = None, root: Path = ROOT) -> dict:
    """Info.plist entries of PRISM.app (BUNDLE(info_plist=...)). Any edit of the plist after the build must be followed
    by `codesign --force --deep --sign -`."""
    v = version(root) if v is None else v
    return {
        "CFBundleName": PRODUCT,
        "CFBundleDisplayName": PRODUCT,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleShortVersionString": v,
        "CFBundleVersion": v,
        "LSMinimumSystemVersion": min_macos(root),
        "NSHumanReadableCopyright": COPYRIGHT,
        "LSApplicationCategoryType": "public.app-category.education",
        "NSHighResolutionCapable": True,
    }


def make_icns(png: Path, out: Path) -> Path:
    """A macOS .icns from a square PNG, with the tools every Mac has (sips, iconutil). macOS only."""
    png, out = Path(png), Path(out)
    iconset = out.with_suffix(".iconset")
    iconset.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            px = size * scale
            name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
            subprocess.run(["sips", "-z", str(px), str(px), str(png), "--out", str(iconset / name)],
                           check=True, capture_output=True)
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)
    return out


def installed_pyside6() -> str:
    from importlib import metadata
    for name in ("PySide6", "PySide6-Essentials"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return ""


def check_pyside6() -> str:
    """The installed PySide6 version; SystemExit when it is one of BAD_PYSIDE6."""
    v = installed_pyside6()
    if v in BAD_PYSIDE6:
        raise SystemExit(f"PySide6 {v} is installed: it is known to crash (see packaging/specutil.py, BAD_PYSIDE6). "
                         f"Install the version of requirements-qt.txt: pip install -r requirements-qt.txt")
    return v


def stamp(root: Path = ROOT) -> str:
    """What a build environment was made from: 'py<Python x.y.z> <hash of STAMP_FILES>'."""
    h = hashlib.sha256()
    for rel in STAMP_FILES:
        h.update((Path(root) / rel).read_bytes().replace(b"\r\n", b"\n"))
    return f"py{platform.python_version()} {h.hexdigest()[:16]}"


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "version"
    if cmd == "version":
        print(version())
    elif cmd == "min-macos":
        print(min_macos())
    elif cmd == "stamp":
        print(stamp())
    elif cmd == "plist":
        print(json.dumps(plist(), indent=1, ensure_ascii=False))
    elif cmd == "check-pyside6":
        print(f"PySide6 {check_pyside6() or '(not installed)'}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
