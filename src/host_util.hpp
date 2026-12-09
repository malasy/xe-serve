// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Small host-side utilities shared by the model loaders.
#include "platform.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace xe2 {

// Round to nearest even, as torch / numpy do when casting float32 to bfloat16.
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// MemAvailable, in bytes. 0 when unavailable. Delegates to the platform layer so the
// same source builds on POSIX (/proc/meminfo) and Win32 (query from the OS).
inline uint64_t mem_available_bytes() {
    return xep::mem_available_bytes();
}

} // namespace xe2
