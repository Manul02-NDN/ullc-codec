#!/usr/bin/env bash
set -euo pipefail

# Cross-compiles `ullc_bench_vulkan_probe` (ARM64 Android NDK, Vulkan 1.1) and runs Gate M2
# on a USB/ADB-connected Android device (e.g. Samsung Galaxy S21 / Mali-G78 or Pixel 8 Pro / Immortalis-G715).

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

echo "[M2] Building ullc_bench_vulkan_probe with NDK: ${ANDROID_NDK_HOME}"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-29 \
  -DULLC_BUILD_GPU_BENCH=ON \
  -DULLC_BUILD_LAB=OFF \
  -DULLC_BUILD_TESTS=OFF

cmake --build "${BUILD_DIR}" --target ullc_bench_vulkan_probe -j

"${REPO_ROOT}/scripts/check_no_fp.sh" "${BUILD_DIR}/CMakeFiles/ullc_normative.dir"

if command -v adb >/dev/null 2>&1 && [[ "$(adb get-state 2>/dev/null || true)" == "device" ]]; then
  echo "[M2] Pushing and executing on connected Android device..."
  adb push "${BUILD_DIR}/ullc_bench_vulkan_probe" /data/local/tmp/ullc_bench_vulkan_probe
  adb shell "chmod +x /data/local/tmp/ullc_bench_vulkan_probe && /data/local/tmp/ullc_bench_vulkan_probe $*"
else
  echo "[M2] Binary ready at: ${BUILD_DIR}/ullc_bench_vulkan_probe"
  echo "[M2] Connect Galaxy S21 (Mali-G78) or Pixel 8 Pro via ADB and re-run to execute."
fi
