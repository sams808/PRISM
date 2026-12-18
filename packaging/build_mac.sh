#!/usr/bin/env bash
# Build PRISM.app and its disk image on a Mac, from a CLEAN virtual environment. From the repository root:
#     bash packaging/build_mac.sh
# Output: dist/PRISM.app and dist/PRISM-<version>-macos-<arm64|x86_64>.dmg. A Mac with Apple silicon builds the arm64
# image, an Intel Mac the x86_64 image (CI builds both: .github/workflows/ci.yml, job build-macos).
# The build environment .venv-build is Python 3.11 (uv, else python3.11) with requirements.txt, requirements-qt.txt and
# the pins of packaging/constraints.txt; it is recreated when its Python or one of those files changed. The bundle's real
# minimum macOS is measured (packaging/macos_minos.py) and the build stops when it exceeds packaging/min_macos.txt.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv-build"
PYV="$VENV/bin/python"
STAMPFILE="$VENV/prism-build-stamp.txt"

# ------------------------------------------------------------------ build environment (recreated when stale)
NOW=""
HAVE=""
[ -x "$PYV" ] && NOW="$("$PYV" packaging/specutil.py stamp 2>/dev/null || true)"
[ -f "$STAMPFILE" ] && HAVE="$(head -n 1 "$STAMPFILE")"
if [ -z "$NOW" ] || [ "$NOW" != "$HAVE" ] || [ "${NOW#py3.11.}" = "$NOW" ]; then
    if [ -d "$VENV" ]; then echo "recreating the stale build environment $VENV"; rm -rf "$VENV"; fi
    if command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.11 "$VENV"
    elif command -v python3.11 >/dev/null 2>&1; then
        python3.11 -m venv "$VENV"
    else
        echo "PRISM builds with Python 3.11: install it (brew install python@3.11) or uv (brew install uv), then run this script again."
        exit 1
    fi
    "$PYV" -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" || { echo "the build environment is not Python 3.11"; exit 1; }
    "$PYV" -m pip install --quiet --upgrade pip
    "$PYV" -m pip install --quiet -r requirements.txt -r requirements-qt.txt pyinstaller -c "$ROOT/packaging/constraints.txt"
    "$PYV" packaging/specutil.py stamp > "$STAMPFILE"
fi
VERSION="$("$PYV" packaging/specutil.py version)"
ARCH="$(uname -m)"
echo "building PRISM $VERSION for $ARCH with Python 3.11 from $VENV"

# ------------------------------------------------------------------ freeze, sign, check, self-test, disk image
"$PYV" -m PyInstaller --noconfirm --clean --log-level WARN packaging/prism.spec --distpath "$ROOT/dist" --workpath "$ROOT/build"
APP="$ROOT/dist/PRISM.app"
# re-sign ad hoc (Apple silicon refuses to run an invalid signature) and verify
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
"$PYV" packaging/macos_minos.py "$APP" --check packaging/min_macos.txt --arch "$ARCH"
LOG="$HOME/Library/Logs/PRISM/prism_distcheck.log"
rm -f "$LOG"
"$APP/Contents/MacOS/PRISM" --distcheck || { cat "$LOG"; echo "distcheck FAILED"; exit 1; }
cat "$LOG"
codesign --verify --deep --strict "$APP"                 # the self-test wrote nothing into the bundle
bash packaging/make_dmg.sh "$APP" "$ROOT/dist/PRISM-$VERSION-macos-$ARCH.dmg"
echo "built $APP and dist/PRISM-$VERSION-macos-$ARCH.dmg"
