#!/usr/bin/env bash
set -euo pipefail

# Cross-compiles `ullc_bench_rans4_m3` (ARM64 Android NDK, NEON integer-only) and runs Gate M3
# 30 Mbps & 65 Mbps rANS + ALF + Gilbert-Elliott burst packet-loss benchmark on ADB-connected Android devices.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-android-m2"

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  for cand in \
    /opt/homebrew/share/android-commandlinetools/ndk/* \
    "${HOME}/Library/Android/sdk/ndk/"* \
    "${ANDROID_HOME:-/nonexistent}/ndk/"*; do
    if [[ -f "${cand}/build/cmake/android.toolchain.cmake" ]]; then
      ANDROID_NDK_HOME="${cand}"
    fi
  done
fi

if [[ -z "${ANDROID_NDK_HOME:-}" || ! -f "${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" ]]; then
  echo "[ERROR] ANDROID_NDK_HOME not found. Export ANDROID_NDK_HOME=/path/to/ndk" >&2
  exit 1
fi

ADB_BIN="${ADB:-}"
if [[ -z "${ADB_BIN}" ]]; then
  for acand in \
    "$(command -v adb 2>/dev/null || true)" \
    /opt/homebrew/share/android-commandlinetools/platform-tools/adb \
    /opt/homebrew/bin/adb \
    "${HOME}/Library/Android/sdk/platform-tools/adb"; do
    if [[ -n "${acand}" && -x "${acand}" ]]; then
      ADB_BIN="${acand}"
      break
    fi
  done
fi

echo "[M3] Building ullc_bench_rans4_m3 with NDK: ${ANDROID_NDK_HOME}"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-29 \
  -DULLC_BUILD_GPU_BENCH=ON \
  -DULLC_BUILD_LAB=OFF \
  -DULLC_BUILD_TESTS=OFF

cmake --build "${BUILD_DIR}" --target ullc_bench_rans4_m3 ullc_bench_vulkan_probe -j

"${REPO_ROOT}/scripts/check_no_fp.sh" "${BUILD_DIR}/CMakeFiles/ullc_normative.dir"

SERIALS=()
if [[ -n "${ADB_BIN}" ]]; then
  if [[ -n "${ANDROID_SERIAL:-}" ]]; then
    SERIALS=("${ANDROID_SERIAL}")
  else
    while IFS= read -r s; do
      [[ -n "${s}" ]] && SERIALS+=("${s}")
    done < <("${ADB_BIN}" devices | awk 'NR>1 && $2=="device" {print $1}')
  fi
fi

if [[ ${#SERIALS[@]} -gt 0 ]]; then
  ORIG_ARGS=("$@")
  for SER in "${SERIALS[@]}"; do
    MODEL="$("${ADB_BIN}" -s "${SER}" shell getprop ro.product.model 2>/dev/null | tr -d '\r')"
    SOC="$("${ADB_BIN}" -s "${SER}" shell getprop ro.soc.model 2>/dev/null | tr -d '\r')"
    echo "================================================================================"
    echo "[M3] Connected device: ${MODEL} | SoC: ${SOC} | Serial: ${SER}"
    echo "================================================================================"
    "${ADB_BIN}" -s "${SER}" push "${BUILD_DIR}/ullc_bench_rans4_m3" /data/local/tmp/ullc_bench_rans4_m3 >/dev/null

    set -- "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"
    REMOTE_ARGS=()
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "--residual-bin" && $# -gt 1 && -f "$2" ]]; then
        echo "[M3] Pushing real 1080p camera residual binary -> /data/local/tmp/ullc_m2_res.bin"
        "${ADB_BIN}" -s "${SER}" push "$2" /data/local/tmp/ullc_m2_res.bin >/dev/null
        REMOTE_ARGS+=("--residual-bin" "/data/local/tmp/ullc_m2_res.bin")
        shift 2
      else
        REMOTE_ARGS+=("$1")
        shift
      fi
    done

    "${ADB_BIN}" -s "${SER}" shell "chmod +x /data/local/tmp/ullc_bench_rans4_m3 && /data/local/tmp/ullc_bench_rans4_m3 ${REMOTE_ARGS[*]:-}"
  done
else
  echo "[M3] Binary ready at: ${BUILD_DIR}/ullc_bench_rans4_m3"
fi
