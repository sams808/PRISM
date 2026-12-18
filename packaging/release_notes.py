"""Release notes of one version: docs/RELEASE_NOTES_v<version>.md, then the downloads, the one-line macOS install and the
first-launch notes (SmartScreen, Gatekeeper). Used by .github/workflows/release.yml:

    python packaging/release_notes.py <version> notes.md      # write notes.md
    python packaging/release_notes.py <version>               # print them (the check-tag job: the file must exist)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ASSETS = ("PRISM-{v}-windows-x64-setup.exe", "PRISM-{v}-windows-x64.zip", "PRISM-{v}-macos-arm64.dmg",
          "PRISM-{v}-macos-x86_64.dmg")
INSTALL_MAC_URL = "https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh"
INSTALL_MAC_LINE = f"curl -fsSL {INSTALL_MAC_URL} | bash"


def notes_path(version: str, root: Path = ROOT) -> Path:
    return Path(root) / "docs" / f"RELEASE_NOTES_v{version}.md"


def asset_names(version: str) -> list[str]:
    return [a.format(v=version) for a in ASSETS]


def notes(version: str, body: str, min_macos: str) -> str:
    """The release-notes file's text followed by the download and install section."""
    if not body.strip():
        raise SystemExit(f"docs/RELEASE_NOTES_v{version}.md is empty: write it before tagging v{version}")
    win_setup, win_zip, mac_arm, mac_intel = asset_names(version)
    return f"""{body.rstrip()}

## Download and install

| Computer | File |
|---|---|
| Windows 10 or 11, 64-bit | `{win_setup}` (installer, no administrator rights needed) or `{win_zip}` (portable folder, unzip and run `PRISM.exe`) |
| Mac with Apple silicon (M1 and later), macOS {min_macos} or later | `{mac_arm}` |
| Mac with an Intel processor, macOS {min_macos} or later | `{mac_intel}` |

`SHA256SUMS.txt` lists the SHA-256 checksum of every file above.

**Windows.** Download `{win_setup}` and run it. SmartScreen may say "Windows protected your PC" because the installer
is not code-signed: click More info > Run anyway. A newer setup installs over an older version; settings and databases
are kept.

**macOS, one line.** Open Terminal (Applications > Utilities) and paste:

```
{INSTALL_MAC_LINE}
```

It picks the disk image for the Mac's processor, checks its checksum and signature, installs PRISM in Applications and
opens it. Run the same line again to update.

**macOS, from the disk image.** PRISM is not notarised by Apple. Drag PRISM to Applications; after the first attempt to
open it, go to System Settings > Privacy & Security and click Open Anyway, or run
`xattr -dr com.apple.quarantine /Applications/PRISM.app` in Terminal. The note "If macOS blocks PRISM.txt" inside the
disk image explains both.

The packaged apps leave out xraylarch (XAS normalisation and EXAFS steps) and glasspy (GlassNet predictions): run PRISM
from a Python install for those (see the README).
"""


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    sys.path.insert(0, str(HERE))
    import specutil
    version = argv[0].lstrip("v")
    path = notes_path(version)
    if not path.is_file():
        raise SystemExit(f"{path.relative_to(ROOT).as_posix()} is missing: write it before tagging v{version}")
    text = notes(version, path.read_text(encoding="utf-8"), specutil.min_macos())
    if len(argv) > 1:
        Path(argv[1]).write_text(text, encoding="utf-8")
        print(f"wrote {argv[1]}")
    else:
        try:                                  # a Windows console or pipe is cp1252; the notes hold dashes and arrows
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
