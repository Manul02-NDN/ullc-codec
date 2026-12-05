#!/usr/bin/env bash
set -euo pipefail

# Gate M4 Live Wi-Fi Radio Reconnaissance Runner (Phone TX -> Studio PC RX)
# Usage:
#   ./scripts/run_burst_probe_m4_android.sh [--mbps 35] [--frames 180] [--port 51220] [--dst <HOST_LAN_IP>]

MBPS="35"
FRAMES="180"
PORT="51220"
TOPOLOGY="studio_eth"
HOST_IP=""
ADB_BIN="${ADB:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mbps)     MBPS="$2"; shift 2 ;;
    --frames)   FRAMES="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --dst)      HOST_IP="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$ADB_BIN" ]]; then
  for cand in "$(command -v adb 2>/dev/null || true)" \
              "/opt/homebrew/share/android-commandlinetools/platform-tools/adb" \
              "$HOME/Library/Android/sdk/platform-tools/adb" \
              "$HOME/Android/Sdk/platform-tools/adb"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      ADB_BIN="$cand"
      break
    fi
  done
fi

if [[ -z "$ADB_BIN" ]]; then
  echo "[ERROR] adb binary not found; set ADB=/path/to/adb" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RX_BIN="$REPO_ROOT/build/ullc_burst_probe_rx"
TX_ANDROID_BIN="$REPO_ROOT/build-android-m2/ullc_burst_probe_tx"

if [[ ! -x "$RX_BIN" || ! -x "$TX_ANDROID_BIN" ]]; then
  echo "[ERROR] Build host (`build/ullc_burst_probe_rx`) and Android (`build-android-m2/ullc_burst_probe_tx`) first." >&2
  exit 1
fi

if [[ -z "$HOST_IP" ]]; then
  if command -v ipconfig >/dev/null 2>&1; then
    HOST_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
  elif command -v hostname >/dev/null 2>&1; then
    HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  fi
fi

if [[ -z "$HOST_IP" ]]; then
  echo "[ERROR] Could not auto-detect Studio PC Wi-Fi IPv4; pass --dst <IP>" >&2
  exit 1
fi

"$ADB_BIN" push "$TX_ANDROID_BIN" /data/local/tmp/ullc_burst_probe_tx >/dev/null
"$ADB_BIN" shell "chmod +x /data/local/tmp/ullc_burst_probe_tx"

"$RX_BIN" --port "$PORT" --timeout-sec 25 &
RX_PID=$!
sleep 0.3

"$ADB_BIN" shell "/data/local/tmp/ullc_burst_probe_tx --dst '$HOST_IP' --topology '$TOPOLOGY' --port '$PORT' --mbps '$MBPS' --frames '$FRAMES'"
wait "$RX_PID"
