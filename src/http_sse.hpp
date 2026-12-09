// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "platform.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace xe2 {

// One timer per active SSE stream, bounded by the HTTP worker pool. It keeps
// running while the request waits for a slot or the backend has no callbacks.
class HttpSseHeartbeat {
    using Clock = std::chrono::steady_clock;
    const xep::sock_t fd_;
    const std::chrono::milliseconds interval_;
    const std::string frame_;
    Clock::time_point deadline_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    std::thread timer_;

    void run() {
        std::unique_lock lock(mu_);
        while (!stopped_) {
            const auto deadline = deadline_;
            if (cv_.wait_until(lock, deadline, [&] { return stopped_; })) return;
            // Data frames only push the deadline back. Check at the old deadline
            // instead of waking the timer for every generated token.
            if (Clock::now() < deadline_) continue;

            const auto size = frame_.size();
            const auto sent = xep::net_send_nb(fd_, frame_.data(), size, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (sent == static_cast<long long>(size)) {
                deadline_ = Clock::now() + interval_;
            } else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                // Backpressure on the socket must not stall the timer or the HTTP worker.
                deadline_ = Clock::now() + std::min(interval_, std::chrono::milliseconds(250));
            } else {
                // A partial frame cannot be followed by application data safely.
                xep::net_shutdown(fd_, SHUT_RDWR);
                return;
            }
        }
    }

public:
    HttpSseHeartbeat(xep::sock_t fd, std::chrono::milliseconds interval, std::string frame = ": keep-alive\n\n")
        : fd_(fd), interval_(interval), frame_(std::move(frame)), deadline_(Clock::now() + interval) {
        if (interval_.count() > 0) timer_ = std::thread([this] { run(); });
    }
    HttpSseHeartbeat(const HttpSseHeartbeat&) = delete;
    HttpSseHeartbeat& operator=(const HttpSseHeartbeat&) = delete;
    ~HttpSseHeartbeat() { stop(); }

    template <class Write>
    bool write(const Write& write_frame) {
        if (!timer_.joinable()) return write_frame();
        std::lock_guard lock(mu_);
        // Hold the lock for the entire frame so comments cannot split a data event.
        if (!write_frame()) return false;
        deadline_ = Clock::now() + interval_;
        return true;
    }

    void stop() {
        if (!timer_.joinable()) return;
        {
            std::lock_guard lock(mu_);
            stopped_ = true;
        }
        cv_.notify_one();
        timer_.join();
    }
};

} // namespace xe2
