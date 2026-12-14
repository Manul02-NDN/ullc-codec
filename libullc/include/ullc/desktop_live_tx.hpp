#pragma once
// Desktop cross-platform ULLC-HE v12.2 Live GPU Transmitter (Vulkan 1.1 Multi-GPU + CPU fallback)

#include "ullc/android_live_tx.hpp"

namespace ullc {

using DesktopLiveTxConfig        = AndroidLiveTxConfig;
using DesktopLiveTxStats         = AndroidLiveTxStats;
using UllcDesktopLiveTransmitter = UllcAndroidLiveTransmitter;

}  // namespace ullc
