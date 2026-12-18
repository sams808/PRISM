#!/usr/bin/env bash
# Disk image for one architecture:  bash packaging/make_dmg.sh dist/PRISM.app dist/PRISM-<version>-macos-<arch>.dmg
# The image holds PRISM.app, a shortcut to /Applications, the first-launch note 'If macOS blocks PRISM.txt'
# (Privacy & Security > Open Anyway, the xattr command, the minimum macOS from packaging/min_macos.txt) and the licence
# (LICENSE, NOTICE.md).
set -euo pipefail
APP="$1"
OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"
MIN_MACOS="$(tr -d '[:space:]' < "$HERE/min_macos.txt")"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/PRISM.app"                       # ditto keeps the code signature and extended attributes
ln -s /Applications "$STAGE/Applications"
sed "s/@MIN_MACOS@/$MIN_MACOS/g" "$HERE/macos_first_launch.txt" > "$STAGE/If macOS blocks PRISM.txt"
cp "$ROOT/LICENSE" "$ROOT/NOTICE.md" "$STAGE/"
codesign --verify --deep --strict --verbose=2 "$STAGE/PRISM.app"
rm -f "$OUT"
# 'hdiutil: create failed - Resource busy' comes and goes on GitHub's macOS runners (a disk-arbitration race): retry
for attempt in 1 2 3 4 5; do
  if hdiutil create -volname "PRISM $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO -imagekey zlib-level=9 -ov "$OUT"; then
    break
  fi
  if [ "$attempt" = 5 ]; then echo "hdiutil create failed 5 times" >&2; exit 1; fi
  echo "hdiutil create failed (attempt $attempt), retrying in $((attempt * 10)) s" >&2
  rm -f "$OUT"
  sleep $((attempt * 10))
done
hdiutil verify "$OUT"
echo "wrote $OUT"
