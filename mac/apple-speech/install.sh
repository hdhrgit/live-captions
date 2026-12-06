#!/bin/sh
# Install or upgrade the captions-dvr Apple speech server (macOS 26
# SpeechAnalyzer) as a LaunchAgent. Run as the user that owns the service
# (not root), from a checkout:
#   ./mac/apple-speech/install.sh                 # port 8098, en-US
#   PORT=8099 MAX_SESSIONS=64 ./mac/apple-speech/install.sh
#   LANGS=zh-CN,ko ./mac/apple-speech/install.sh # also speech models for these languages
# Translation to English uses the languages downloaded in System Settings >
# General > Language & Region > Translation Languages (the installer lists
# what is missing).
# Needs macOS 26 and Xcode 26 or its Command Line Tools (macOS 26 SDK).
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
PREFIX="$HOME/captions-apple-speech"
PORT=${PORT:-8098}
LOCALE=${APPLE_LOCALE:-en-US}
LANGS=${LANGS:-}
MAX_SESSIONS=${MAX_SESSIONS:-128}   # streams at once; a Mac mini M4 kept up with 160
LABEL=com.captions-dvr.apple-speech
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/captions-apple-speech.log"

OS=$(sw_vers -productVersion)
echo "macOS $OS on $(uname -m)"
if [ "${OS%%.*}" -lt 26 ]; then
    echo "FAIL: needs macOS 26 or later (SpeechAnalyzer); this Mac has $OS"
    exit 1
fi
[ "$(uname -m)" = arm64 ] || echo "warning: not Apple Silicon; SpeechTranscriber may not be available"
if ! SDK=$(xcrun --sdk macosx --show-sdk-version); then
    echo "FAIL: no Xcode or Command Line Tools: run  xcode-select --install"
    exit 1
fi
echo "macOS SDK $SDK ($(xcode-select -p))"
if [ "${SDK%%.*}" -lt 26 ]; then
    echo "FAIL: needs the macOS 26 SDK (Xcode 26 or Command Line Tools 26); this one is $SDK."
    echo "      Update Xcode or the Command Line Tools in Software Update, then run this again."
    exit 1
fi
swift --version

echo "Building (swift build -c release)..."
(cd "$SRC" && swift build -c release)
mkdir -p "$PREFIX/bin" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
# Replace, not overwrite in place: macOS kills (SIGKILL) a signed binary
# whose file was rewritten under its cached code signature ("Killed: 9").
rm -f "$PREFIX/bin/apple-speech"
cp "$SRC/.build/release/apple-speech" "$PREFIX/bin/apple-speech"

echo "Speech models for $LOCALE${LANGS:+ and $LANGS} (download once)..."
APPLE_LOCALE="$LOCALE" "$PREFIX/bin/apple-speech" --install "$LANGS"

sed -e "s|@PREFIX@|$PREFIX|g" -e "s|@PORT@|$PORT|g" -e "s|@LOCALE@|$LOCALE|g" \
    -e "s|@MAX_SESSIONS@|$MAX_SESSIONS|g" -e "s|@LOG@|$LOG|g" "$SRC/$LABEL.plist" > "$PLIST"
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Waiting for the service (log: $LOG)..."
# nc -z prints nothing while the port is closed (the service starts in a few s)
i=0
until nc -z localhost "$PORT"; do
    i=$((i + 1))
    if [ $i -ge 15 ]; then
        echo "FAIL: nothing listening on port $PORT after 15 s; last log lines:"
        tail -n 30 "$LOG"
        exit 1
    fi
    sleep 1
done
curl -fsS "http://localhost:$PORT/health"
echo
echo "OK: Apple speech server on port $PORT"
