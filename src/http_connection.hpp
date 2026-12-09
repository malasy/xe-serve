// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "http_worker_pool.hpp"
#include "platform.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>

namespace xe2 {

struct HttpRequest {
    std::string method;
    std::string path;
    bool keep_alive = false;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline bool add_request_header(std::unordered_map<std::string, std::string>& headers,
                               const std::string& line) {
    const auto colon = line.find(':');
    if (colon == std::string::npos || colon == 0) return false;
    auto key = to_lower_ascii(line.substr(0, colon));
    if (std::ranges::any_of(key, [](unsigned char ch) {
        return !std::isalnum(ch) && std::string_view("!#$%&'*+-.^_`|~").find(ch) == std::string_view::npos;
    })) return false;

    const auto first = line.find_first_not_of(" \t", colon + 1);
    auto value = first == std::string::npos ? std::string() : line.substr(first, line.find_last_not_of(" \t") - first + 1);
    auto pos = headers.find(key);
    if (pos == headers.end()) {
        headers.emplace(std::move(key), std::move(value));
    } else if (key == "transfer-encoding" || (key == "content-length" && pos->second != value)) {
        return false;
    } else if (key == "connection") {
        pos->second += "," + value;
    } else {
        pos->second = std::move(value);
    }
    return true;
}

inline bool connection_closes(const std::string& value) {
    std::istringstream names(to_lower_ascii(value));
    std::string name;
    while (std::getline(names, name, ',')) {
        const auto first = name.find_first_not_of(" \t");
        if (first != std::string::npos && name.substr(first, name.find_last_not_of(" \t") - first + 1) == "close")
            return true;
    }
    return false;
}

template <class EnsureBytes>
int read_chunk_trailers(std::string& stream, std::string& read_ahead, size_t limit, EnsureBytes ensure_bytes) {
    // The zero chunk is followed by optional trailer fields and an empty line.
    size_t trailer_pos = 0;
    while (true) {
        const size_t line = stream.find("\r\n", trailer_pos);
        if (line == std::string::npos) {
            if (stream.size() > limit) return 413;
            const int st = ensure_bytes(stream.size() + 1);
            if (st != 0) return st;
            continue;
        }
        if (line > limit) return 413;
        if (line == trailer_pos) {
            read_ahead = stream.substr(line + 2);
            return 0;
        }
        const auto field = std::string_view(stream).substr(trailer_pos, line - trailer_pos);
        const auto colon_pos = field.find(':');
        if (colon_pos == std::string_view::npos || colon_pos == 0) return 400;
        const auto name = to_lower_ascii(std::string(field.substr(0, colon_pos)));
        if (name == "content-length" || name == "transfer-encoding") return 400;
        trailer_pos = line + 2;
    }
}

template <class Stop, class Read, class Handle, class ReadError>
void run_http_connection(xep::sock_t fd, const Stop& stop, Read read, const Handle& handle, const ReadError& read_error,
                         double keep_alive_idle_seconds = 15.0) {
    xep::net_set_timeout(fd, SO_RCVTIMEO, 30000);
    xep::net_set_timeout(fd, SO_SNDTIMEO, 30000);
    xep::net_set_int_opt(fd, IPPROTO_TCP, TCP_NODELAY, 1);

    constexpr int max_requests = 100;
    std::string read_ahead;
    for (int n = 1; n <= max_requests && !stop(); ++n) {
        if (n > 1 && read_ahead.empty() && !wait_keepalive(fd, stop, keep_alive_idle_seconds)) return;
        HttpRequest req;
        if (const int rc = read(fd, req, read_ahead)) {
            if (!stop() && !peer_disconnected(fd)) read_error(rc);
            return;
        }
        bool reused = false;
        handle(fd, req, req.keep_alive && n < max_requests, reused);
        if (!reused) return;
    }
}

} // namespace xe2
