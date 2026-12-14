cmake_minimum_required(VERSION 3.22)

project(ullc-codec
  VERSION 0.12.2
  DESCRIPTION "ULLC v12.2 Ultra-Low-Latency Video Codec & Wireless Transport"
  LANGUAGES CXX
)

if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

option(ULLC_BUILD_TESTS     "Build libullc deterministic unit tests" ON)
option(ULLC_BUILD_LAB       "Build Gate M1 raw capture & RT-paced HW replay harness" ON)
set(_ULLC_DEFAULT_BENCH OFF)
if(APPLE OR WIN32)
  set(_ULLC_DEFAULT_BENCH ON)
endif()
option(ULLC_BUILD_GPU_BENCH "Build standalone CPU/GPU microbenchmarks (Gate M2/M3/M5)" ${_ULLC_DEFAULT_BENCH})
option(ULLC_BUILD_D3D11_RECEIVER "Build Gate M5 WIN32 D3D11 HLSL CS 5.0 zero-copy receiver engine" ${WIN32})

find_package(Threads REQUIRED)

# ==============================================================================
# 1. Normative Integer-Only Core (ullc_normative)
#    Strictly deterministic across x86_64 and ARM64; zero floating-point ops!
#    Verified in CI by scripts/check_no_fp.sh over compiled object files.
# ==============================================================================
add_library(ullc_normative STATIC
  libullc/src/normative/edct8x8.cpp
  libullc/src/normative/dequant.cpp
  libullc/src/normative/slot_bank.cpp
  libullc/src/normative/interp_obmc.cpp
  libullc/src/normative/deblock8x8.cpp
  libullc/src/normative/rans4.cpp
  libullc/src/normative/gf256_ew_rlc.cpp
)

set_target_properties(ullc_normative PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ullc_normative PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  $<INSTALL_INTERFACE:include>
)

    if(MSVC)
      target_compile_options(ullc_normative PRIVATE /W4 /WX /wd4324 /fp:strict /permissive-)
    else()
      target_compile_options(ullc_normative PRIVATE
        -Wall -Wextra -Wconversion -Werror
        -fno-fast-math -ffp-contract=off
      )
      if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        # Target arch comes from CMAKE_OSX_ARCHITECTURES, not the host (arm64 cross-builds on Intel CI, universal
        # builds): `-Xarch_x86_64` applies SSSE3 only to the x86_64 slice.
        if(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
          target_compile_options(ullc_normative PRIVATE "SHELL:-Xarch_x86_64 -mssse3")
        endif()
      elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        target_compile_options(ullc_normative PRIVATE -mssse3)
      endif()
    endif()

# ==============================================================================
# 2. Full Codec & Rate-Control Library (libullc)
# ==============================================================================
add_library(ullc STATIC
  libullc/src/encoder/delta_solver.cpp
  libullc/src/encoder/ois_observer.cpp
)
add_library(ULLC::ullc ALIAS ullc)

set_target_properties(ullc PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ullc PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ullc PUBLIC ullc_normative Threads::Threads)
if(WIN32)
  target_link_libraries(ullc PUBLIC ws2_32 qwave avrt)
endif()

if(MSVC)
  target_compile_options(ullc PRIVATE /W4 /WX /wd4324 /permissive-)
else()
  target_compile_options(ullc PRIVATE -Wall -Wextra -Werror)
endif()

# ==============================================================================
# 3. Gate M1 Hardware Metrology & Replay Harness (ullc_lab)
# ==============================================================================
if(ULLC_BUILD_LAB AND NOT WIN32)
  set(ULLC_LAB_SOURCES
    lab/ullc_hw_replay.hpp
    lab/ullc_capture.hpp
  )
  set(ULLC_LAB_LIBS Threads::Threads)

  if(APPLE)
    list(APPEND ULLC_LAB_SOURCES
      lab/ullc_hw_replay_apple.hpp
      lab/ullc_hw_replay_apple.mm
      lab/ullc_capture_apple.mm
    )
    list(APPEND ULLC_LAB_LIBS
      "-framework VideoToolbox"
      "-framework CoreMedia"
      "-framework CoreVideo"
      "-framework CoreFoundation"
      "-framework Foundation"
    )
  elseif(ANDROID)
    list(APPEND ULLC_LAB_SOURCES
      lab/ullc_hw_replay_android.hpp
      lab/ullc_hw_replay_android.cpp
      lab/ullc_capture_android.cpp
    )
    list(APPEND ULLC_LAB_LIBS log mediandk android)
  endif()

  add_library(ullc_lab STATIC ${ULLC_LAB_SOURCES})
  set_target_properties(ullc_lab PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    LINKER_LANGUAGE CXX
  )
  target_include_directories(ullc_lab PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(ullc_lab PUBLIC ${ULLC_LAB_LIBS})
endif()

# ==============================================================================
# 4. Unit & Normative Determinism Tests
# ==============================================================================
if(ULLC_BUILD_TESTS AND NOT ANDROID AND NOT IOS)
  enable_testing()

  add_executable(ullc_tests
    libullc/tests/test_ullc_core.cpp
  )
  target_link_libraries(ullc_tests PRIVATE ullc)
  if(MSVC)
    target_compile_options(ullc_tests PRIVATE /W4 /WX /wd4324 /wd4127)
  else()
    target_compile_options(ullc_tests PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME ullc_tests COMMAND ullc_tests)
endif()

# ==============================================================================
# 5. Standalone GPU & CPU/NEON Microbenchmarks (Gate M2 & Gate M3)
# ==============================================================================
if(ULLC_BUILD_GPU_BENCH)
  add_executable(ullc_bench_rans4_m3
    bench_gpu/host/bench_rans4_m3.cpp
  )
  if(MSVC)
    target_compile_options(ullc_bench_rans4_m3 PRIVATE /W4 /WX /wd4324 /permissive-)
  else()
    target_compile_options(ullc_bench_rans4_m3 PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ullc_bench_rans4_m3 PRIVATE ullc Threads::Threads)
  if(ULLC_BUILD_TESTS AND NOT ANDROID AND NOT IOS)
    add_test(NAME ullc_rans4_m3_smoke COMMAND ullc_bench_rans4_m3 --smoke)
  endif()

  if(APPLE AND NOT IOS)
    add_executable(ullc_bench_metal_probe
      bench_gpu/host/bench_metal_probe.mm
    )
    target_compile_definitions(ullc_bench_metal_probe PRIVATE
      ULLC_METAL_SHADER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/bench_gpu/shaders/obmc_fdct_probe.metal"
    )
    target_compile_options(ullc_bench_metal_probe PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(ullc_bench_metal_probe PRIVATE
      ullc
      "-framework Metal"
      "-framework Foundation"
    )
    if(ULLC_BUILD_TESTS)
      add_test(NAME ullc_metal_probe_smoke COMMAND ullc_bench_metal_probe --smoke)
    endif()
  endif()

  if(ANDROID)
    add_executable(ullc_bench_vulkan_probe
      bench_gpu/host/bench_vulkan_probe.cpp
    )
    target_compile_options(ullc_bench_vulkan_probe PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(ullc_bench_vulkan_probe PRIVATE ullc vulkan log dl)
  elseif(NOT APPLE)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
      add_executable(ullc_bench_vulkan_probe
        bench_gpu/host/bench_vulkan_probe.cpp
      )
      if(MSVC)
        target_compile_options(ullc_bench_vulkan_probe PRIVATE /W4 /WX /permissive-)
      else()
        target_compile_options(ullc_bench_vulkan_probe PRIVATE -Wall -Wextra -Werror)
      endif()
      target_link_libraries(ullc_bench_vulkan_probe PRIVATE ullc Vulkan::Vulkan)
      if(ULLC_BUILD_TESTS)
        add_test(NAME ullc_vulkan_probe_smoke COMMAND ullc_bench_vulkan_probe --smoke)
      endif()
    endif()
  endif()
endif()

# ==============================================================================
# 6. Gate M4 & M5 Wireless Radio Reconnaissance Suite (ULLC Burst Probe TX & RX)
# ==============================================================================
if(UNIX OR WIN32)
  add_executable(ullc_burst_probe_tx
    lab/burst_probe_tx.cpp
  )
  if(MSVC)
    target_compile_options(ullc_burst_probe_tx PRIVATE /W4 /WX /wd4324 /permissive-)
  else()
    target_compile_options(ullc_burst_probe_tx PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ullc_burst_probe_tx PRIVATE ullc Threads::Threads)

  add_executable(ullc_burst_probe_rx
    lab/burst_probe_rx.cpp
  )
  if(MSVC)
    target_compile_options(ullc_burst_probe_rx PRIVATE /W4 /WX /wd4324 /permissive-)
  else()
    target_compile_options(ullc_burst_probe_rx PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ullc_burst_probe_rx PRIVATE ullc Threads::Threads)

  if(UNIX AND ULLC_BUILD_TESTS AND NOT ANDROID AND NOT IOS)
    add_test(
      NAME ullc_burst_probe_loopback_smoke
      COMMAND /bin/sh -c "$<TARGET_FILE:ullc_burst_probe_rx> --port 51299 --timeout-sec 5 & RX_PID=$!; sleep 0.2; $<TARGET_FILE:ullc_burst_probe_tx> --dst 127.0.0.1 --port 51299 --smoke; wait $RX_PID"
    )
  endif()
endif()

# ==============================================================================
# 7. Gate M5 Direct3D 11 HLSL CS 5.0 Zero-Copy Receiver Engine (`ullc_d3d11_receiver`)
#    Kept strictly optional & WIN32-only so `lanvid_core` (iOS/Android) stays pure!
# ==============================================================================
if(WIN32 AND ULLC_BUILD_D3D11_RECEIVER)
  add_library(ullc_d3d11_receiver STATIC
    libullc/src/receiver/d3d11_receiver_win32.cpp
  )
  add_library(ULLC::d3d11_receiver ALIAS ullc_d3d11_receiver)
  set_target_properties(ullc_d3d11_receiver PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_d3d11_receiver PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
    $<INSTALL_INTERFACE:include>
  )
  if(MSVC)
    target_compile_options(ullc_d3d11_receiver PRIVATE /W4 /WX /wd4324 /permissive-)
  else()
    target_compile_options(ullc_d3d11_receiver PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ullc_d3d11_receiver PUBLIC ullc d3d11 dxgi d3dcompiler)

  if(ULLC_BUILD_TESTS)
    add_executable(ullc_test_d3d11_m5
      bench_gpu/host/test_d3d11_receiver_m5.cpp
    )
    if(MSVC)
      target_compile_options(ullc_test_d3d11_m5 PRIVATE /W4 /WX /wd4324 /wd4127 /permissive-)
    else()
      target_compile_options(ullc_test_d3d11_m5 PRIVATE -Wall -Wextra -Werror)
    endif()
    target_link_libraries(ullc_test_d3d11_m5 PRIVATE ullc_d3d11_receiver)
    add_test(NAME ullc_test_d3d11_m5 COMMAND ullc_test_d3d11_m5)
  endif()

  # Live receiver probe (no OBS): per-second finalize/drop/dirty-layer diagnostics for LAN cameras
  add_executable(ullc_rx_probe bench_gpu/host/rx_probe_win.cpp)
  if(MSVC)
    target_compile_options(ullc_rx_probe PRIVATE /W4 /WX /wd4324 /permissive-)
  endif()
  target_link_libraries(ullc_rx_probe PRIVATE ullc_d3d11_receiver)
endif()

# ==============================================================================
# 8. Gate M5.4 Android Live Camera2 + Vulkan + 3T rANS4 + EW-RLC Transmitter
# ==============================================================================
if(ANDROID)
  add_library(ullc_android_tx STATIC
    libullc/src/transmitter/android_live_tx.cpp
    libullc/src/vulkan/vulkan_tx_encoder.cpp
  )
  add_library(ULLC::android_tx ALIAS ullc_android_tx)
  set_target_properties(ullc_android_tx PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_android_tx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  )
  target_compile_options(ullc_android_tx PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(ullc_android_tx PUBLIC ullc android log dl)
elseif(UNIX AND NOT IOS)
  add_library(ullc_android_tx STATIC
    libullc/src/transmitter/android_live_tx.cpp
  )
  add_library(ULLC::android_tx ALIAS ullc_android_tx)
  set_target_properties(ullc_android_tx PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_android_tx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  )
  target_compile_options(ullc_android_tx PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(ullc_android_tx PUBLIC ullc Threads::Threads)
endif()

# ==============================================================================
# 9. Gate M6 Apple Metal MSL 2.4 Live Encoder (`ullc_metal_encoder`) & Test T30
# ==============================================================================
if(APPLE)
  set(_ULLC_METAL_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/libullc/src/metal/ullc_encoder_v12_2.metal")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ULLC_METAL_SHADER_SRC}")
  file(READ "${_ULLC_METAL_SHADER_SRC}" _ULLC_MSL_BODY)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/ullc_encoder_v12_2_msl.inc"
       "R\"ULLCMSL(\n${_ULLC_MSL_BODY}\n)ULLCMSL\"\n")

  add_library(ullc_metal_encoder STATIC
    libullc/src/metal/ullc_metal_encoder.mm
  )
  add_library(ULLC::metal_encoder ALIAS ullc_metal_encoder)
  set_target_properties(ullc_metal_encoder PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_metal_encoder
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
    PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
  )
  target_compile_options(ullc_metal_encoder PRIVATE -fobjc-arc -Wall -Wextra -Werror)
  target_link_libraries(ullc_metal_encoder PUBLIC
    ullc
    "-framework Metal"
    "-framework CoreVideo"
    "-framework Foundation"
  )

  add_library(ullc_ios_tx STATIC
    libullc/src/transmitter/ios_live_tx.mm
  )
  add_library(ULLC::ios_tx ALIAS ullc_ios_tx)
  set_target_properties(ullc_ios_tx PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_ios_tx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  )
  target_compile_options(ullc_ios_tx PRIVATE -fobjc-arc -Wall -Wextra -Werror)
  set(_ULLC_IOS_TX_LIBS
    ullc_metal_encoder
    "-framework CoreMedia"
    "-framework CoreVideo"
    "-framework Foundation"
  )
  if(IOS)
    list(APPEND _ULLC_IOS_TX_LIBS "-framework CoreMotion")
  endif()
  target_link_libraries(ullc_ios_tx PUBLIC ${_ULLC_IOS_TX_LIBS})

  if(ULLC_BUILD_TESTS AND NOT IOS)
    add_executable(ullc_test_metal_m6
      bench_gpu/host/test_metal_encoder_m6.mm
    )
    target_compile_options(ullc_test_metal_m6 PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    target_link_libraries(ullc_test_metal_m6 PRIVATE ullc_ios_tx)
    add_test(
      NAME ullc_test_metal_m6
      COMMAND ullc_test_metal_m6 --shader "${_ULLC_METAL_SHADER_SRC}" --full-selftest
    )
    set_tests_properties(ullc_test_metal_m6 PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# ==============================================================================
# 10. Gate M8-A Vulkan full-GPU TX encoder, silicon test T40 (desktop Vulkan 1.1; needs only the Vulkan headers,
#     the loader is opened at run time)
# ==============================================================================
if(ULLC_BUILD_TESTS AND NOT ANDROID AND NOT APPLE)
  find_path(ULLC_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
  if(ULLC_VULKAN_INCLUDE_DIR)
    add_executable(ullc_test_vulkan_tx_m8
      bench_gpu/host/test_vulkan_tx_m8.cpp
      libullc/src/vulkan/vulkan_tx_encoder.cpp
    )
    target_include_directories(ullc_test_vulkan_tx_m8 SYSTEM PRIVATE "${ULLC_VULKAN_INCLUDE_DIR}")
    if(MSVC)
      target_compile_options(ullc_test_vulkan_tx_m8 PRIVATE /W4 /WX /wd4324 /permissive-)
    else()
      target_compile_options(ullc_test_vulkan_tx_m8 PRIVATE -Wall -Wextra -Werror)
    endif()
    target_link_libraries(ullc_test_vulkan_tx_m8 PRIVATE ullc ${CMAKE_DL_LIBS})
    add_test(NAME ullc_test_vulkan_tx_m8 COMMAND ullc_test_vulkan_tx_m8)
    set_tests_properties(ullc_test_vulkan_tx_m8 PROPERTIES SKIP_RETURN_CODE 77)
    if(WIN32 AND TARGET ullc_d3d11_receiver)
      add_executable(ullc_test_e2e_t42
        bench_gpu/host/test_e2e_t42.cpp
        libullc/src/vulkan/vulkan_tx_encoder.cpp
      )
      target_include_directories(ullc_test_e2e_t42 SYSTEM PRIVATE "${ULLC_VULKAN_INCLUDE_DIR}")
      if(MSVC)
        target_compile_options(ullc_test_e2e_t42 PRIVATE /W4 /WX /wd4324 /permissive-)
      endif()
      target_link_libraries(ullc_test_e2e_t42 PRIVATE ullc ullc_d3d11_receiver d3d11 dxgi)
      add_test(NAME ullc_test_e2e_t42 COMMAND ullc_test_e2e_t42)
    endif()
  endif()
endif()

# ==============================================================================
# 11. Desktop Multi-Camera Live Transmitter (`ullc_desktop_tx` — Windows/Linux Vulkan + CPU fallback, macOS)
# ==============================================================================
if(NOT ANDROID AND NOT IOS)
  set(_ULLC_DESKTOP_TX_SRCS
    libullc/src/transmitter/android_live_tx.cpp
  )
  if(NOT APPLE)
    find_path(ULLC_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h
      HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include"
    )
    if(ULLC_VULKAN_INCLUDE_DIR)
      list(APPEND _ULLC_DESKTOP_TX_SRCS libullc/src/vulkan/vulkan_tx_encoder.cpp)
    endif()
  endif()

  add_library(ullc_desktop_tx STATIC ${_ULLC_DESKTOP_TX_SRCS})
  add_library(ULLC::desktop_tx ALIAS ullc_desktop_tx)
  set_target_properties(ullc_desktop_tx PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ullc_desktop_tx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libullc/include>
  )
  if(NOT APPLE AND ULLC_VULKAN_INCLUDE_DIR)
    target_include_directories(ullc_desktop_tx SYSTEM PRIVATE "${ULLC_VULKAN_INCLUDE_DIR}")
    target_compile_definitions(ullc_desktop_tx PUBLIC ULLC_ENABLE_VULKAN_TX=1)
  endif()
  if(MSVC)
    target_compile_options(ullc_desktop_tx PRIVATE /W4 /WX /wd4324 /wd4127 /permissive-)
  else()
    target_compile_options(ullc_desktop_tx PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ullc_desktop_tx PUBLIC ullc Threads::Threads ${CMAKE_DL_LIBS})
endif()
