// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "platform.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include <cerrno>

namespace xe2 {

inline bool peer_disconnected(xep::sock_t fd) {
    constexpr short gone = POLLRDHUP | POLLHUP | POLLERR | POLLNVAL;
    xep::pollfd pfd{fd, gone, 0};
    return xep::net_poll(&pfd, 1, 0) > 0 && (pfd.revents & gone);
}

template <class Stop>
bool wait_keepalive(xep::sock_t fd, const Stop& stop, double idle_seconds = 15.0) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + duration_cast<steady_clock::duration>(duration<double>(idle_seconds));
    while (!stop() && steady_clock::now() < deadline) {
        xep::pollfd pfd{fd, POLLIN | POLLRDHUP, 0};
        const int ready = xep::net_poll(&pfd, 1, 200);
        if (ready > 0) return (pfd.revents & POLLIN) != 0;
        if (ready < 0 && errno != EINTR) return false;
    }
    return false;
}

class HttpWorkerPool {
    using Handle = std::function<void(xep::sock_t)>;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<xep::sock_t> pending_;
    std::set<xep::sock_t> active_;
    std::vector<std::thread> threads_;
    Handle handle_;
    size_t max_pending_;
    bool stopping_ = false;

    void run() {
        for (;;) {
            xep::sock_t fd;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                if (stopping_) return;
                fd = pending_.front();
                pending_.pop_front();
                active_.insert(fd);
            }
            try { handle_(fd); } catch (...) {}
            {
                std::lock_guard lock(mu_);
                active_.erase(fd);
                xep::net_close(fd);
            }
        }
    }

public:
    HttpWorkerPool(size_t workers, size_t max_pending, Handle handle)
        : handle_(std::move(handle)), max_pending_(max_pending) {
        try {
            threads_.reserve(workers);
            for (size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { run(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    HttpWorkerPool(const HttpWorkerPool&) = delete;
    HttpWorkerPool& operator=(const HttpWorkerPool&) = delete;
    ~HttpWorkerPool() { stop(); }

    // Ownership transfers to the pool on success only. Capacity is workers + max_pending connections in total, so a
    // descriptor that a free worker has not dequeued yet (thread not scheduled) does not count against the queue.
    bool enqueue(xep::sock_t fd) {
        {
            std::lock_guard lock(mu_);
            if (stopping_ || pending_.size() + active_.size() >= threads_.size() + max_pending_) return false;
            pending_.push_back(fd);
        }
        cv_.notify_one();
        return true;
    }

    void stop() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
            for (xep::sock_t fd : pending_) xep::net_close(fd);
            pending_.clear();
            for (xep::sock_t fd : active_) xep::net_shutdown(fd, SHUT_RDWR);
        }
        cv_.notify_all();
        for (auto& worker : threads_) if (worker.joinable()) worker.join();
    }
};

class GpuRequestGate {
    std::mutex mu_;
    std::condition_variable cv_;
    bool busy_ = false;

public:
    class Lease {
        GpuRequestGate* owner_ = nullptr;
    public:
        template <class Stop>
        Lease(GpuRequestGate& gate, bool serialize, xep::sock_t fd, const Stop& stop) {
            if (!serialize) {
                allowed = !stop() && !peer_disconnected(fd);
                return;
            }
            std::unique_lock lock(gate.mu_);
            while (gate.busy_ && !stop() && !peer_disconnected(fd))
                gate.cv_.wait_for(lock, std::chrono::milliseconds(200));
            if (stop() || peer_disconnected(fd)) return;
            gate.busy_ = true;
            owner_ = &gate;
            allowed = true;
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            if (!owner_) return;
            {
                std::lock_guard lock(owner_->mu_);
                owner_->busy_ = false;
            }
            owner_->cv_.notify_one();
        }
        bool allowed = false;
    };
};

} // namespace xe2
