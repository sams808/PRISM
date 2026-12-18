#!/bin/bash
# Install or update PRISM on a Mac from the latest GitHub release, in one Terminal line:
#
#     curl -fsSL https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh | bash
#
# Why it works the first time: files that curl downloads carry no quarantine attribute, so macOS does not stop the app
# at its first launch. A disk image downloaded with a browser, Mail, Messages or AirDrop is quarantined: PRISM is not
# notarised by Apple, so macOS then blocks its first launch until System Settings > Privacy & Security > Open Anyway.
# Before installing, this script checks the disk image against the release's SHA256SUMS.txt and verifies the app's
# signature, so nothing altered on the way is installed.
#
# What it does: checks macOS (14 Sonoma or later) and the processor (Apple silicon or Intel), downloads the matching
# disk image and SHA256SUMS.txt of the release, compares the checksum, mounts the image read-only, verifies the app's
# signature, refuses while PRISM runs, copies the app next to the old one and swaps it in (/Applications, or
# ~/Applications when /Applications cannot be written), verifies the installed copy, and opens PRISM.
#
# Options (environment variables, placed before 'bash' in the line above):
#   PRISM_VERSION=<version>          a given release instead of the latest (the number without the v)
#   PRISM_INSTALL_DIR=/path          where PRISM.app goes (default /Applications, else ~/Applications)
#   PRISM_NO_OPEN=1                  do not open PRISM at the end
#   PRISM_SELFTEST=1                 run PRISM's self-test (--distcheck) after installing (about a minute)
# Written for the bash 3.2 that macOS ships with.
set -eu

REPO="sams808/PRISM"
APP_NAME="PRISM.app"
MIN_MACOS=14

say() { printf '%s\n' "$*"; }
fail() {
    printf '\nPRISM was NOT installed: %s\n' "$*" >&2
    exit 1
}

# ---------------------------------------------------------------------------------------------- this Mac
[ "$(uname -s)" = "Darwin" ] || fail "this installer is for macOS."
MACOS="$(sw_vers -productVersion)"
MAJOR="${MACOS%%.*}"
case "$MAJOR" in ''|*[!0-9]*) fail "could not read the macOS version ($MACOS)." ;; esac
if [ "$MAJOR" -lt "$MIN_MACOS" ]; then
    fail "PRISM needs macOS $MIN_MACOS Sonoma or later, and this Mac has macOS $MACOS. Update macOS in System Settings > General > Software Update (if this Mac can run macOS $MIN_MACOS), then run this line again."
fi
# Apple silicon even when Terminal itself runs under Rosetta (uname -m would say x86_64 there)
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then ARCH="arm64"; CHIP="Apple silicon"
else ARCH="x86_64"; CHIP="Intel"; fi
say "This Mac: macOS $MACOS, $CHIP ($ARCH)."

# ---------------------------------------------------------------------------------------------- the release
VERSION="${PRISM_VERSION:-}"
if [ -z "$VERSION" ]; then
    # github.com/<repo>/releases/latest redirects to .../releases/tag/v<version> (no API rate limit)
    URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" || true)"
    VERSION="${URL##*/tag/}"
    VERSION="${VERSION#v}"
    case "$VERSION" in ''|*[!0-9.]*) fail "could not find the latest PRISM release (no internet connection, or no published release yet?). Opened: '$URL'." ;; esac
fi
DMG_NAME="PRISM-$VERSION-macos-$ARCH.dmg"
BASE="https://github.com/$REPO/releases/download/v$VERSION"
say "Installing PRISM $VERSION ($DMG_NAME)."

TMP="$(mktemp -d "${TMPDIR:-/tmp}/prism-install.XXXXXX")"
MNT="$TMP/mnt"
cleanup() {
    if [ -d "$MNT" ]; then        # detach whatever is mounted there (a folder that is no mount point: a harmless error)
        hdiutil detach -quiet "$MNT" 2>/dev/null || hdiutil detach -force -quiet "$MNT" 2>/dev/null || true
    fi
    rm -rf "$TMP" 2>/dev/null || true
}
trap cleanup EXIT

say "Downloading ..."
curl -fL --retry 3 --progress-bar -o "$TMP/$DMG_NAME" "$BASE/$DMG_NAME" || fail "the download of $BASE/$DMG_NAME failed."
curl -fsSL --retry 3 -o "$TMP/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt" || fail "the download of SHA256SUMS.txt failed."

# ---------------------------------------------------------------------------------------------- checks
EXPECTED="$(awk -v f="$DMG_NAME" '$2 == f || $2 == "*" f {print $1}' "$TMP/SHA256SUMS.txt")"
ACTUAL="$(shasum -a 256 "$TMP/$DMG_NAME" | awk '{print $1}')"
[ -n "$EXPECTED" ] || fail "SHA256SUMS.txt of the release does not list $DMG_NAME."
[ "$EXPECTED" = "$ACTUAL" ] || fail "the disk image does not match the release's checksum (expected $EXPECTED, got $ACTUAL). Run the line again."
say "Checksum OK."

mkdir -p "$MNT"
ATTACHED=""
for attempt in 1 2 3; do
    if hdiutil attach -readonly -nobrowse -noautoopen -quiet -mountpoint "$MNT" "$TMP/$DMG_NAME"; then ATTACHED=1; break; fi
    sleep $((attempt * 3))
done
[ -n "$ATTACHED" ] || fail "the disk image could not be opened."
[ -d "$MNT/$APP_NAME" ] || fail "the disk image holds no $APP_NAME."
codesign --verify --deep --strict "$MNT/$APP_NAME" 2>/dev/null || fail "the signature of the app in the disk image does not verify."
say "Signature OK."

# ---------------------------------------------------------------------------------------------- install
DEST="${PRISM_INSTALL_DIR:-}"
if [ -z "$DEST" ]; then
    if [ -w /Applications ]; then DEST="/Applications"; else DEST="$HOME/Applications"; fi
fi
mkdir -p "$DEST" || fail "could not create the folder $DEST."
[ -w "$DEST" ] || fail "this account cannot write in $DEST. Run the line from an administrator account, or set PRISM_INSTALL_DIR to a folder of your own."

if pgrep -x PRISM >/dev/null 2>&1; then          # asked, not forced: no Automation prompt, no unsaved work lost
    fail "PRISM is running: quit it first (menu PRISM > Quit PRISM, or Command-Q), then run the line again."
fi

# a complete new copy next to the old one, then swapped in (never a half-written app)
NEW="$DEST/.PRISM-$VERSION-installing.app"
rm -rf "$NEW"
ditto "$MNT/$APP_NAME" "$NEW" || fail "could not copy PRISM into $DEST (is the disk full?)."
hdiutil detach -quiet "$MNT" 2>/dev/null || true
if [ -e "$DEST/$APP_NAME" ]; then
    if ! rm -rf "$DEST/$APP_NAME" 2>/dev/null; then
        rm -rf "$NEW"
        fail "macOS did not let Terminal replace the PRISM already in $DEST. Allow it in System Settings > Privacy & Security > App Management (switch Terminal on), or drag the old PRISM to the Trash, then run the line again."
    fi
fi
mv "$NEW" "$DEST/$APP_NAME" || fail "could not move PRISM into place in $DEST."
APP="$DEST/$APP_NAME"
xattr -dr com.apple.quarantine "$APP" 2>/dev/null || true      # nothing to remove after curl; harmless
codesign --verify --deep --strict "$APP" 2>/dev/null || fail "the installed copy's signature does not verify."
GOT="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist" 2>/dev/null || true)"
say "Installed: $APP (version $GOT)."

if [ "${PRISM_SELFTEST:-0}" = "1" ]; then
    say "Running the self-test (about a minute) ..."
    if ! "$APP/Contents/MacOS/PRISM" --distcheck; then
        printf '\nPRISM is installed in %s, but its self-test FAILED: see ~/Library/Logs/PRISM/prism_distcheck.log.\n' "$DEST" >&2
        exit 1
    fi
    say "Self-test OK (~/Library/Logs/PRISM/prism_distcheck.log)."
fi

if [ "${PRISM_NO_OPEN:-0}" != "1" ]; then
    say "Opening PRISM ..."
    open "$APP" || fail "PRISM is installed in $DEST but did not open: open it from there."
fi
say ""
say "Done. PRISM $VERSION is in $DEST: open it from there, or with Spotlight (Command-Space, PRISM)."
say "To update later, run the same line again."
