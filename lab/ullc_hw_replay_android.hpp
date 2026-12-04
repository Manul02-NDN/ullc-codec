#pragma once

#include <memory>

#include "lab/ullc_hw_replay.hpp"

namespace lanvid::lab {

#if defined(__ANDROID__)
// Creates an async Android NDK AMediaCodec replay encoder (Exynos MFC / Tensor BigWave / Qualcomm).
// Enforces:
//  - Explicit HW component name when provided (rejects software c2.google.* / OMX.google.*)
//  - KEY_OPERATING_RATE = fps, KEY_PRIORITY = 0, KEY_MAX_B_FRAMES = 0, COLOR_RANGE_FULL
//  - Exact AMediaCodec_getInputFormat() stride & slice-height (e.g. 1088) UV offset + edge padding
//  - Synchronous "request-sync" = 0 directly before queueInputBuffer() on the ByteBuffer ALooper
//  - Dedicated output reader thread stamping steady_now_ns() and logging actual getOutputFormat()
std::unique_ptr<IHwReplayEncoder> create_android_mc_replay_encoder(const ReplayEncoderConfig& cfg);
#endif

} // namespace lanvid::lab
