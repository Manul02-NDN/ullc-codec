#if defined(__APPLE__)

#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "lab/ullc_capture.hpp"

namespace lanvid::lab {

namespace {

constexpr size_t kApplePageSize = 16384ull;

inline size_t align_up_16k(size_t n) noexcept {
    return (n + kApplePageSize - 1ull) & ~(kApplePageSize - 1ull);
}

inline bool write_all(int fd, const uint8_t* ptr, size_t len) noexcept {
    size_t done = 0;
    while (done < len) {
        const ssize_t w = ::write(fd, ptr + done, len - done);
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

} // namespace

bool AppleAlignedRawRingWriter::open(const std::string& raw_path,
                                     size_t ring_bytes,
                                     size_t flush_chunk_bytes) {
    close();

    flush_chunk_ = std::max<size_t>(kApplePageSize, align_up_16k(flush_chunk_bytes));
    ring_cap_ = std::max<size_t>(flush_chunk_ * size_t(4), align_up_16k(ring_bytes));
    // Ensure ring capacity is an exact multiple of flush_chunk_ so wrap-around writes stay 16 KB aligned.
    ring_cap_ = ((ring_cap_ + flush_chunk_ - size_t(1)) / flush_chunk_) * flush_chunk_;

    void* mem = nullptr;
    if (::posix_memalign(&mem, kApplePageSize, ring_cap_) != 0 || !mem) {
        return false;
    }
    ring_ = static_cast<uint8_t*>(mem);
    // Pre-fault ring pages before AVFoundation starts delivering 1080p60 callbacks.
    for (size_t off = 0; off < ring_cap_; off += kApplePageSize) {
        ring_[off] = 0;
    }

    fd_ = ::open(raw_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_ < 0) {
        std::free(ring_);
        ring_ = nullptr;
        return false;
    }

    // Bypass unified buffer cache on APFS during high-rate 186.6 MB/s streaming to protect Jetsam RAM.
    ::fcntl(fd_, F_NOCACHE, 1);

    head_.store(0, std::memory_order_relaxed);
    tail_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    io_error_.store(false, std::memory_order_relaxed);
    total_written_.store(0, std::memory_order_relaxed);
    frames_pushed_.store(0, std::memory_order_relaxed);
    frames_dropped_.store(0, std::memory_order_relaxed);

    writer_thread_ = std::thread(&AppleAlignedRawRingWriter::writer_loop, this);
    return true;
}

bool AppleAlignedRawRingWriter::push_nv12_frame(const uint8_t* y_src, int y_stride,
                                                const uint8_t* uv_src, int uv_stride,
                                                int width, int height) {
    if (!ring_ || fd_ < 0 || !y_src || !uv_src || width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
        return false;
    }
    if (io_error_.load(std::memory_order_acquire)) {
        frames_dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const size_t y_sz = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t uv_sz = y_sz / 2;
    const size_t frame_sz = y_sz + uv_sz;

    const size_t h = head_.load(std::memory_order_relaxed);
    const size_t t = tail_.load(std::memory_order_acquire);
    const size_t used = h - t;
    if (used + frame_sz > ring_cap_) {
        frames_dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    auto write_ring = [&](const uint8_t* src, size_t n, size_t& cursor) {
        size_t pos = cursor % ring_cap_;
        const size_t first = std::min(n, ring_cap_ - pos);
        std::memcpy(ring_ + pos, src, first);
        if (first < n) {
            std::memcpy(ring_, src + first, n - first);
        }
        cursor += n;
    };

    size_t cursor = h;
    if (y_stride == width) {
        write_ring(y_src, y_sz, cursor);
    } else {
        for (int row = 0; row < height; ++row) {
            write_ring(y_src + static_cast<size_t>(row) * static_cast<size_t>(y_stride),
                       static_cast<size_t>(width), cursor);
        }
    }

    const int ch = height / 2;
    if (uv_stride == width) {
        write_ring(uv_src, uv_sz, cursor);
    } else {
        for (int row = 0; row < ch; ++row) {
            write_ring(uv_src + static_cast<size_t>(row) * static_cast<size_t>(uv_stride),
                       static_cast<size_t>(width), cursor);
        }
    }

    head_.store(cursor, std::memory_order_release);
    frames_pushed_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void AppleAlignedRawRingWriter::writer_loop() {
    while (!stop_.load(std::memory_order_acquire)) {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_relaxed);
        const size_t avail = h - t;
        if (avail >= flush_chunk_) {
            const size_t pos = t % ring_cap_;
            const size_t to_write = std::min(flush_chunk_, ring_cap_ - pos);
            if (!write_all(fd_, ring_ + pos, to_write)) {
                io_error_.store(true, std::memory_order_release);
                break;
            }
            tail_.store(t + to_write, std::memory_order_release);
            total_written_.fetch_add(to_write, std::memory_order_relaxed);
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Drain remaining bytes: write full 16 KB aligned pages while F_NOCACHE is active,
    // then disable F_NOCACHE for the final sub-page tail and ftruncate to exact byte size.
    const size_t h = head_.load(std::memory_order_acquire);
    size_t t = tail_.load(std::memory_order_relaxed);

    while (!io_error_.load(std::memory_order_acquire) && (h - t) >= kApplePageSize) {
        const size_t pos = t % ring_cap_;
        const size_t contig = std::min(h - t, ring_cap_ - pos);
        const size_t aligned = contig & ~(kApplePageSize - 1ull);
        if (aligned == 0) break;
        if (!write_all(fd_, ring_ + pos, aligned)) {
            io_error_.store(true, std::memory_order_release);
            break;
        }
        t += aligned;
        tail_.store(t, std::memory_order_release);
        total_written_.fetch_add(aligned, std::memory_order_relaxed);
    }

    if (!io_error_.load(std::memory_order_acquire) && h > t) {
        ::fcntl(fd_, F_NOCACHE, 0);
        while (h > t) {
            const size_t pos = t % ring_cap_;
            const size_t chunk = std::min(h - t, ring_cap_ - pos);
            if (!write_all(fd_, ring_ + pos, chunk)) {
                io_error_.store(true, std::memory_order_release);
                break;
            }
            t += chunk;
            tail_.store(t, std::memory_order_release);
            total_written_.fetch_add(chunk, std::memory_order_relaxed);
        }
    } else {
        ::fcntl(fd_, F_NOCACHE, 0);
    }

    if (fd_ >= 0 && !io_error_.load(std::memory_order_acquire)) {
        ::ftruncate(fd_, static_cast<off_t>(total_written_.load(std::memory_order_relaxed)));
    }
}

bool AppleAlignedRawRingWriter::close() {
    stop_.store(true, std::memory_order_release);
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }
    const bool ok = !io_error_.load(std::memory_order_acquire);
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (ring_) {
        std::free(ring_);
        ring_ = nullptr;
    }
    ring_cap_ = 0;
    flush_chunk_ = 0;
    return ok;
}

int64_t apple_convert_capture_pts_to_host_ns(const void* cm_sample_buffer_ref,
                                             const void* session_sync_clock_ref) {
    if (!cm_sample_buffer_ref) return 0;
    auto sbuf = reinterpret_cast<CMSampleBufferRef>(const_cast<void*>(cm_sample_buffer_ref));
    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sbuf);
    if (!CMTIME_IS_VALID(pts)) return 0;

    CMTime host_pts = pts;
    if (session_sync_clock_ref) {
        auto sync_clock = reinterpret_cast<CMClockOrTimebaseRef>(const_cast<void*>(session_sync_clock_ref));
        host_pts = CMSyncConvertTime(pts, sync_clock, CMClockGetHostTimeClock());
    }
    if (!CMTIME_IS_VALID(host_pts) || host_pts.timescale <= 0) return 0;
    return static_cast<int64_t>((static_cast<double>(host_pts.value) * 1e9) /
                                static_cast<double>(host_pts.timescale));
}

} // namespace lanvid::lab

extern "C" int lv_apple_query_thermal_state(void) {
    // 0 = Nominal, 1 = Fair, 2 = Serious, 3 = Critical
    return static_cast<int>([[NSProcessInfo processInfo] thermalState]);
}

#endif // defined(__APPLE__)
