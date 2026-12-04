#pragma once

#include <memory>

#include "lab/ullc_hw_replay.hpp"

namespace lanvid::lab {

#if defined(__APPLE__)
// Creates an async Apple VideoToolbox replay encoder (macOS & iOS).
// Strictly uses 420f (FullRange NV12) + BT.709 FullRange attachments, Infinite GOP
// (IDR strictly on force_idr), and supports both standard RealTime and
// kVTVideoEncoderSpecification_EnableLowLatencyRateControl with exact FrameDropped tracking.
std::unique_ptr<IHwReplayEncoder> create_apple_vt_replay_encoder(const ReplayEncoderConfig& cfg);
#endif

} // namespace lanvid::lab
