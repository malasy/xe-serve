// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-resident & Low-RAM NVMe-backed Qwen4 Per-Layer N-gram Embedding (PLE) table & O(1) exact hasher.
// Supports:
//   Format 0: BF16               (256 B/row -> 38.15 GiB for 160,003,584 rows)
//   Format 1: INT8_ROW128        (130 B/row: 128 int8 + 1 bf16 scale -> 19.37 GiB)
//   Format 2: INT4_HAD128_ROW128 ( 66 B/row:  64 packed nibbles + 1 bf16 scale -> 9.83 GiB)
//   Format 3: LM4_GLOBAL_ROW128  ( 64 B/row:  64 packed nibbles, 16-entry FP32 Lloyd-Max codebook
//                                 in header reserved[0..7] -> 9.54 GiB, 20.12 dB SQNR, 0 weight folding!)
//
// Head geometry (row width = num_heads * head_dim BF16 = ple_embed_dim; head_dim is 128 or 160):
//   header v1 ("XE4NGR1\0", version 1): fixed 16 heads = 2 orders x 8, head_dim 128 (Qwen4-35B-A3B, ple_embed_dim 2048).
//   header v2 ("XE4NGR1\0", version 2): explicit num_heads <= 32, heads_per_ngram and head_dim. Heads [0, hpn) hash the
//     bigram, heads [hpn, 2*hpn) hash the trigram.
//   Flash-Next table contract (file `ngram_lm4_row160.bin`, written by the FP8 -> LM4 converter):
//     version 2, format 3 (LM4), head_dim 160, row_bytes 80 (160 packed nibbles, element 2i in the low nibble of byte i,
//     element 2i+1 in the high nibble), num_heads 16 (2 x heads_per_ngram 8), ple_embed_dim 2560,
//     the 16 FP32 Lloyd-Max centroids of THAT model at header byte offset 584 (reserved[0..7]); the loader decodes with
//     exactly those centroids and never substitutes another model's codebook.
//   Per-format row bytes: BF16 2*head_dim, INT8_ROW 130 (head_dim 128) or head_dim+2, INT4_HAD128 66 (head_dim 128 only),
//   LM4 head_dim/2. head_dim 160 is not a Hadamard-128 multiple, so INT4_HAD128 rejects it.
//   check_geometry() cross-checks the table against config.json (ple_embed_dim / heads_per_ngram / ngram_size)
//   and fails closed on any mismatch instead of letting a wrong stride corrupt every PLE row.
//
// Residency modes (--ngram-residency auto|ram|nvme|mmap, or XE_NGRAM_RESIDENCY):
//   - ram:  mmap + MADV_HUGEPAGE + prefault + mlock (requires MemAvailable >= table + 4 GiB)
//   - nvme: O_DIRECT aligned pread() + bounded sharded row cache (default 256 MiB -> runs on 8-16 GB RAM!)
//           Prefill batches (M > 16) read only the missing rows, in ascending file offset, once per 4 KiB span.
//   - mmap: demand-paged mmap + MADV_RANDOM (NO prefault, NO mlock, NO MADV_HUGEPAGE) + high-QD gather
//   - auto: ram when MemAvailable >= table + 4 GiB (+ the routed-expert mirror when --moe-cache-slots is on), otherwise nvme (fallback mmap if O_DIRECT unavailable)

#include "env_num.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <exception>
#include <fstream>
#include <iostream>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <cstddef>
#include <utility>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "platform.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif

namespace xe2 {

enum class Qwen4NgramFormat : uint32_t {
    BF16               = 0,
    INT8_ROW128        = 1,
    INT4_HAD128_ROW128 = 2,
    LM4_GLOBAL_ROW128  = 3,
};

enum class Qwen4NgramResidency : uint32_t {
    AUTO = 0,
    RAM  = 1,
    NVME = 2,
    MMAP = 3,
};

struct Qwen4NgramHeader {
    char     magic[8];          // "XE4NGR1\0"
    uint32_t version;           // 1
    uint32_t format;            // Qwen4NgramFormat
    uint64_t num_rows;          // 160,003,584
    uint32_t head_dim;          // 128
    uint32_t row_bytes;         // 256, 130, 66, or 64
    int64_t  eos_token_id;      // 248044
    int64_t  multipliers[3];    // layer_multipliers[0..2]
    uint64_t vocab_sizes[16];   // ngram_heads_vocab_sizes[0..15]
    uint64_t offsets[16];       // ngram_heads_offsets[0..15]
    uint64_t reserved[8];       // Format 3 (LM4): 16x FP32 centroids (64 bytes); else zero
};

// Version 2: explicit head geometry. Same magic; `version` selects the layout. Fits in kDataOffset (4096).
struct Qwen4NgramHeaderV2 {
    char     magic[8];          // "XE4NGR1\0"
    uint32_t version;           // 2
    uint32_t format;            // Qwen4NgramFormat
    uint64_t num_rows;
    uint32_t head_dim;          // 128 or 160
    uint32_t row_bytes;         // function of (format, head_dim): see Qwen4NgramTable::expected_row_bytes
    int64_t  eos_token_id;
    int64_t  multipliers[3];
    uint32_t num_heads;         // 2 * heads_per_ngram, <= kMaxHeads
    uint32_t heads_per_ngram;   // heads hashed per n-gram order (order 2, then order 3)
    uint64_t vocab_sizes[32];
    uint64_t offsets[32];
    uint64_t reserved[8];       // Format 3 (LM4): 16x FP32 centroids (64 bytes); else zero
};
static_assert(sizeof(Qwen4NgramHeader) <= 4096 && sizeof(Qwen4NgramHeaderV2) <= 4096,
              "n-gram headers must fit before the 4096-byte data offset");
// tools/convert_ngram_lm4.py writes the 16 LM4 centroids into `reserved` at these byte offsets (RESERVED_OFFSET there).
static_assert(offsetof(Qwen4NgramHeader, reserved) == 320 && offsetof(Qwen4NgramHeaderV2, reserved) == 584,
              "header layout changed: update RESERVED_OFFSET in tools/convert_ngram_lm4.py");

// Persistent PLE workers. 0 (the default) selects clamp(hardware_concurrency, 8, 16).
inline int ngram_worker_thread_count(int n_threads = 0) {
    if (n_threads <= 0) {
        const size_t n = std::clamp<size_t>(std::thread::hardware_concurrency(), 8, 16);
        n_threads = (int)n;
    }
    return std::max(1, n_threads);
}

class NgramWorkerPool {
public:
    explicit NgramWorkerPool(int n_threads = 0) {
        n_threads = ngram_worker_thread_count(n_threads);
        threads_.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            threads_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~NgramWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : threads_) if (th.joinable()) th.join();
    }
    int size() const { return (int)threads_.size(); }
    void parallel_for(int n_items, const std::function<void(int)>& fn) {
        if (n_items <= 1) {
            if (n_items == 1) fn(0);
            return;
        }
        std::unique_lock<std::mutex> lk(call_mu_);
        {
            std::lock_guard<std::mutex> wlk(mu_);
            fn_ = &fn;
            n_items_ = n_items;
            next_idx_.store(0, std::memory_order_relaxed);
            first_err_ = nullptr;
            active_ = std::min((int)threads_.size(), n_items);
            remaining_ = active_;
            ++gen_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> wlk(mu_);
        cv_done_.wait(wlk, [this]() { return remaining_ == 0; });
        std::exception_ptr err = first_err_;
        fn_ = nullptr;
        wlk.unlock();
        if (err) std::rethrow_exception(err);
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [this, my_gen]() { return gen_ != my_gen; });
            if (stop_) return;
            my_gen = gen_;
            if (tid >= active_) continue;
            const auto* fn = fn_;
            const int n = n_items_;
            lk.unlock();

            std::exception_ptr local_err = nullptr;
            for (;;) {
                int i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                try {
                    (*fn)(i);
                } catch (...) {
                    if (!local_err) local_err = std::current_exception();
                }
            }

            lk.lock();
            if (local_err && !first_err_) first_err_ = local_err;
            if (--remaining_ == 0) cv_done_.notify_one();
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    const std::function<void(int)>* fn_ = nullptr;
    int n_items_ = 0;
    std::atomic<int> next_idx_{0};
    int active_ = 0;
    int remaining_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::exception_ptr first_err_ = nullptr;
};

class Qwen4NgramTable {
public:
    static constexpr size_t kDataOffset = 4096;
    static constexpr size_t kNumCacheShards = 64;

    Qwen4NgramFormat format = Qwen4NgramFormat::BF16;
    Qwen4NgramResidency active_residency = Qwen4NgramResidency::RAM;
    uint64_t num_rows = 0;
    uint32_t head_dim = 128;
    uint32_t row_bytes = 256;
    int64_t  eos_token_id = 248044;
    int64_t  multipliers[3]{};
    static constexpr int kMaxHeads = 32;
    uint32_t num_heads = 16;          // row width = num_heads * head_dim
    uint32_t heads_per_ngram = 8;     // heads per n-gram order (bigram, then trigram)
    uint64_t vocab_sizes[kMaxHeads]{};
    uint64_t offsets[kMaxHeads]{};
    uint16_t lm4_lut_bf16[16]{};

    ~Qwen4NgramTable() { close(); }

    void close() {
        if (mapped_) {
            if (mlocked_ && mlocked_bytes_ > 0) xep::mem_unlock(mapped_, mlocked_bytes_);
            mlocked_bytes_ = 0;
            xep::file_munmap(mapped_, mapped_size_);
        }
        mapped_ = nullptr;
        data_ = nullptr;
        mapped_size_ = 0;
        mlocked_ = false;
        cache_keys_.clear();
        cache_keys_.shrink_to_fit();
        cache_vals_.clear();
        cache_vals_.shrink_to_fit();
        cache_slots_ = 0;
        table_bytes_ = 0;
        residency_mode_label_ = "none";
        nvme_reads_.store(0, std::memory_order_relaxed);
        if (fd_buf_ != xep::kInvalidFd) { xep::file_close(fd_buf_); fd_buf_ = xep::kInvalidFd; }
        if (fd_ != xep::kInvalidFd) { xep::file_close(fd_); fd_ = xep::kInvalidFd; }
    }

    static size_t read_mem_available_bytes() {
        return xep::mem_available_bytes();
    }

    static Qwen4NgramResidency parse_residency(const std::string& s) {
        if (s.empty() || s == "auto") return Qwen4NgramResidency::AUTO;
        if (s == "ram")  return Qwen4NgramResidency::RAM;
        if (s == "nvme") return Qwen4NgramResidency::NVME;
        if (s == "mmap") return Qwen4NgramResidency::MMAP;
        throw std::runtime_error("Qwen4NgramTable: unknown --ngram-residency '" + s +
                                 "' (expected auto|ram|nvme|mmap)");
    }

    static inline uint16_t f32_to_bf16_rn(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t lsb = (u >> 16) & 1u;
        return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = ((uint32_t)b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Parsed, version-normalised header (v1: 16 heads = 2 x 8; v2: explicit geometry).
    struct ParsedHeader {
        uint32_t format = 0, head_dim = 0, row_bytes = 0, num_heads = 0, heads_per_ngram = 0;
        uint64_t num_rows = 0;
        int64_t  eos_token_id = 0;
        int64_t  multipliers[3]{};
        uint64_t vocab_sizes[kMaxHeads]{};
        uint64_t offsets[kMaxHeads]{};
        uint64_t reserved[8]{};
    };

    // Reads and validates the header of `path` (magic, version 1|2, format, head_dim, row_bytes, head counts).
    // Throws std::runtime_error (fail-closed) on anything it does not recognise.
    static ParsedHeader read_header(xep::fd_t fd, const std::string& path) {
        union { Qwen4NgramHeader v1; Qwen4NgramHeaderV2 v2; } raw;
        std::memset(&raw, 0, sizeof(raw));
        long long n = xep::file_pread(fd, &raw, sizeof(raw), 0);
        if (n < (long long)sizeof(Qwen4NgramHeader)) {
            throw std::runtime_error("Qwen4NgramTable: failed to read header: " + path);
        }
        if (std::memcmp(raw.v1.magic, "XE4NGR1\0", 8) != 0 || (raw.v1.version != 1 && raw.v1.version != 2)) {
            throw std::runtime_error("Qwen4NgramTable: invalid magic/version in " + path);
        }
        ParsedHeader h;
        if (raw.v1.version == 1) {
            h.format = raw.v1.format; h.head_dim = raw.v1.head_dim; h.row_bytes = raw.v1.row_bytes;
            h.num_rows = raw.v1.num_rows; h.eos_token_id = raw.v1.eos_token_id;
            for (int i = 0; i < 3; ++i) h.multipliers[i] = raw.v1.multipliers[i];
            h.num_heads = 16; h.heads_per_ngram = 8;
            for (int i = 0; i < 16; ++i) { h.vocab_sizes[i] = raw.v1.vocab_sizes[i]; h.offsets[i] = raw.v1.offsets[i]; }
            std::memcpy(h.reserved, raw.v1.reserved, sizeof(h.reserved));
        } else {
            if (n < (long long)sizeof(Qwen4NgramHeaderV2)) {
                throw std::runtime_error("Qwen4NgramTable: truncated v2 header: " + path);
            }
            h.format = raw.v2.format; h.head_dim = raw.v2.head_dim; h.row_bytes = raw.v2.row_bytes;
            h.num_rows = raw.v2.num_rows; h.eos_token_id = raw.v2.eos_token_id;
            for (int i = 0; i < 3; ++i) h.multipliers[i] = raw.v2.multipliers[i];
            h.num_heads = raw.v2.num_heads; h.heads_per_ngram = raw.v2.heads_per_ngram;
            if (h.num_heads < 2 || h.num_heads > (uint32_t)kMaxHeads || h.heads_per_ngram == 0 ||
                h.num_heads != 2 * h.heads_per_ngram) {
                throw std::runtime_error("Fail-closed: Qwen4NgramTable v2 head geometry (num_heads=" +
                                         std::to_string(h.num_heads) + ", heads_per_ngram=" +
                                         std::to_string(h.heads_per_ngram) + ") must satisfy num_heads == 2 * heads_per_ngram <= " +
                                         std::to_string(kMaxHeads));
            }
            for (int i = 0; i < kMaxHeads; ++i) { h.vocab_sizes[i] = raw.v2.vocab_sizes[i]; h.offsets[i] = raw.v2.offsets[i]; }
            std::memcpy(h.reserved, raw.v2.reserved, sizeof(h.reserved));
        }
        const uint32_t want_rb = expected_row_bytes(h.format, h.head_dim);
        if (want_rb == 0) {
            throw std::runtime_error("Qwen4NgramTable: unsupported format or head_dim (format=" + std::to_string(h.format) +
                                     ", head_dim=" + std::to_string(h.head_dim) + ") in " + path);
        }
        if (h.row_bytes != want_rb) {
            throw std::runtime_error("Fail-closed: Qwen4NgramTable row_bytes mismatch (format=" +
                                     std::to_string(h.format) + ", head_dim=" + std::to_string(h.head_dim) +
                                     ", got=" + std::to_string(h.row_bytes) +
                                     ", expected=" + std::to_string(want_rb) + ") in " + path);
        }
        return h;
    }

    // Bytes of one head row, or 0 when (format, head_dim) is not a supported combination. head_dim 128 keeps every
    // original format; head_dim 160 (Flash-Next) supports BF16 / INT8_ROW / LM4. INT4_HAD128 needs 128-wide blocks.
    static uint32_t expected_row_bytes(uint32_t format, uint32_t head_dim) {
        if (head_dim != 128 && head_dim != 160) return 0;
        switch (format) {
            case 0: return 2u * head_dim;
            case 1: return head_dim + 2u;
            case 2: return head_dim == 128 ? 66u : 0u;
            case 3: return head_dim / 2u;
            default: return 0;
        }
    }

    // Lightweight header-only format probe for non-zero TP ranks (avoids mapping the 10-30 GiB table).
    static Qwen4NgramFormat peek_format(const std::string& path) {
        xep::fd_t fd = xep::file_open_read(path.c_str());
        if (fd == xep::kInvalidFd) throw std::runtime_error("Qwen4NgramTable: failed to open " + path);
        ParsedHeader h;
        try { h = read_header(fd, path); } catch (...) { xep::file_close(fd); throw; }
        xep::file_close(fd);
        return static_cast<Qwen4NgramFormat>(h.format);
    }

    struct Geometry { uint32_t num_heads, heads_per_ngram, head_dim; };

    // Header-only geometry probe.
    static Geometry peek_geometry(const std::string& path) {
        xep::fd_t fd = xep::file_open_read(path.c_str());
        if (fd == xep::kInvalidFd) throw std::runtime_error("Qwen4NgramTable: failed to open " + path);
        ParsedHeader h;
        try { h = read_header(fd, path); } catch (...) { xep::file_close(fd); throw; }
        xep::file_close(fd);
        return {h.num_heads, h.heads_per_ngram, h.head_dim};
    }

    // Row width of one gathered PLE vector in BF16 elements (= config ple_embed_dim).
    int row_width() const { return (int)(num_heads * head_dim); }

    // Process-wide PLE worker count: clamp(hardware_concurrency, 8, 16).
    static int worker_threads() { return worker_pool().size(); }

    // Cross-check the table against config.json. The hasher only implements bigram + trigram orders
    // (ngram_size == 3), heads [0,hpn) = bigram and [hpn,2*hpn) = trigram; any other combination, or a table
    // whose width differs from ple_embed_dim, fails closed before a single row is gathered.
    static void check_geometry(uint32_t tbl_heads, uint32_t tbl_hpn, uint32_t tbl_head_dim, int ple_embed_dim, int cfg_heads_per_ngram, int cfg_ngram_size) {
        if (cfg_ngram_size != 3) {
            throw std::runtime_error("Fail-closed: Qwen4NgramTable implements bigram+trigram hashing only (config ngram_size=" +
                                     std::to_string(cfg_ngram_size) + ", expected 3)");
        }
        if (tbl_hpn != (uint32_t)cfg_heads_per_ngram) {
            throw std::runtime_error("Fail-closed: Qwen4NgramTable heads_per_ngram=" + std::to_string(tbl_hpn) +
                                     " != config heads_per_ngram=" + std::to_string(cfg_heads_per_ngram));
        }
        if ((long)tbl_heads * (long)tbl_head_dim != (long)ple_embed_dim) {
            throw std::runtime_error("Fail-closed: Qwen4NgramTable row width " + std::to_string((long)tbl_heads * (long)tbl_head_dim) +
                                     " (" + std::to_string(tbl_heads) + " heads x " + std::to_string(tbl_head_dim) +
                                     ") != config ple_embed_dim " + std::to_string(ple_embed_dim));
        }
    }

    // ram_reserve_bytes: host RAM another consumer needs (the MoE expert mirror). `auto` keeps the table in RAM only when
    // MemAvailable covers table + 4 GiB + that reserve; an explicit --ngram-residency ram ignores it.
    void load(const std::string& path, bool require_mlock = true,
              const std::string& residency_opt = "", size_t cache_mb = 256, size_t ram_reserve_bytes = 0) {
        close();
        std::string rmode = residency_opt;
        if (rmode.empty()) {
            if (const char* env_r = std::getenv("XE_NGRAM_RESIDENCY")) rmode = env_r;
        }
        if (std::getenv("XE_NGRAM_CACHE_MB") != nullptr) {
            cache_mb = (size_t)env_int("XE_NGRAM_CACHE_MB", (long long)cache_mb, 16, 16384);
        }
        Qwen4NgramResidency req_mode = parse_residency(rmode);

        fd_ = xep::file_open_read(path.c_str());
        if (fd_ == xep::kInvalidFd) {
            throw std::runtime_error("Qwen4NgramTable: failed to open " + path);
        }
        uint64_t file_bytes = 0;
        if (!xep::file_size(fd_, file_bytes) || (size_t)file_bytes < kDataOffset) {
            close();
            throw std::runtime_error("Qwen4NgramTable: file too small: " + path);
        }
        ParsedHeader hdr;
        try {
            hdr = read_header(fd_, path);
        } catch (...) {
            close();
            throw;
        }
        format = static_cast<Qwen4NgramFormat>(hdr.format);
        num_rows = hdr.num_rows;
        head_dim = hdr.head_dim;
        row_bytes = hdr.row_bytes;
        eos_token_id = hdr.eos_token_id;
        num_heads = hdr.num_heads;
        heads_per_ngram = hdr.heads_per_ngram;
        for (int i = 0; i < 3; ++i) multipliers[i] = hdr.multipliers[i];
        uint64_t max_end = 0;
        for (uint32_t h = 0; h < num_heads; ++h) {
            vocab_sizes[h] = hdr.vocab_sizes[h];
            offsets[h] = hdr.offsets[h];
            if (vocab_sizes[h] == 0) {
                close();
                throw std::runtime_error("Qwen4NgramTable: zero head vocab size");
            }
            max_end = std::max(max_end, offsets[h] + vocab_sizes[h]);
        }
        if (max_end > num_rows) {
            close();
            throw std::runtime_error("Qwen4NgramTable: head offset+vocab exceeds num_rows");
        }
        if (format == Qwen4NgramFormat::LM4_GLOBAL_ROW128) {
            if (row_bytes != head_dim / 2) {
                close();
                throw std::runtime_error("Qwen4NgramTable: LM4 format requires row_bytes == head_dim / 2");
            }
            float centroids[16];
            std::memcpy(centroids, hdr.reserved, sizeof(centroids));
            for (int i = 0; i < 16; ++i) lm4_lut_bf16[i] = f32_to_bf16_rn(centroids[i]);
        }
        // Fail closed on the row count before it is multiplied by anything. num_rows and row_bytes both come
        // from the file header, so `kDataOffset + num_rows * row_bytes` can wrap to a small value: a 4096-byte
        // file declaring num_rows = 2^63 passes a wrapped truncation test, mmap() then maps one page while every
        // gather indexes rows out to 2^63 * row_bytes -> out-of-bounds read. Bound the row count by the bytes the
        // file actually holds, in division form, so no untrusted product is ever computed.
        if (num_rows == 0) {
            close();
            throw std::runtime_error("Fail-closed: Qwen4NgramTable num_rows == 0 in " + path);
        }
        if (row_bytes == 0) {
            close();
            throw std::runtime_error("Fail-closed: Qwen4NgramTable row_bytes == 0 in " + path);
        }
        const uint64_t data_bytes = (uint64_t)st.st_size - (uint64_t)kDataOffset;
        if (num_rows > data_bytes / (uint64_t)row_bytes) {
            close();
            throw std::runtime_error("Fail-closed: Qwen4NgramTable num_rows=" + std::to_string(num_rows) +
                                     " x row_bytes=" + std::to_string(row_bytes) + " needs more bytes than " + path +
                                     " holds (" + std::to_string(data_bytes) + " data bytes)");
        }
        if (num_rows > (std::numeric_limits<uint64_t>::max() - (uint64_t)kDataOffset) / (uint64_t)row_bytes) {
            close();
            throw std::runtime_error("Fail-closed: Qwen4NgramTable byte size overflows uint64 for " + path);
        }
        uint64_t expected_bytes = kDataOffset + num_rows * (uint64_t)row_bytes;
        if (file_bytes < expected_bytes) {
            close();
            throw std::runtime_error("Qwen4NgramTable: truncated file " + path);
        }

        size_t avail = read_mem_available_bytes();
        size_t table_bytes = (size_t)(num_rows * (uint64_t)row_bytes);
        table_bytes_ = (uint64_t)table_bytes;
        bool fits_ram = (avail == 0) || (avail >= table_bytes + (4ULL << 30));

        if (req_mode == Qwen4NgramResidency::RAM) {
            if (require_mlock && !fits_ram) {
                close();
                throw std::runtime_error(
                    "Qwen4NgramTable: --ngram-residency ram requires MemAvailable >= table + 4 GiB "
                    "(available=" + std::to_string(avail >> 20) + " MiB, table=" +
                    std::to_string(table_bytes >> 20) + " MiB). Use --ngram-residency auto or nvme.");
            }
            active_residency = Qwen4NgramResidency::RAM;
        } else if (req_mode == Qwen4NgramResidency::AUTO) {
            const bool fits_with_reserve = fits_ram && (avail == 0 || avail >= table_bytes + (4ULL << 30) + ram_reserve_bytes);
            active_residency = fits_with_reserve ? Qwen4NgramResidency::RAM : Qwen4NgramResidency::NVME;
        } else {
            active_residency = req_mode;
        }

        const char* fname = (format == Qwen4NgramFormat::BF16) ? "BF16"
                          : (format == Qwen4NgramFormat::INT8_ROW128) ? "INT8_ROW128"
                          : (format == Qwen4NgramFormat::INT4_HAD128_ROW128) ? "INT4_HAD128_ROW128"
                          : (head_dim == 160 ? "LM4_GLOBAL_ROW160" : "LM4_GLOBAL_ROW128");

        if (active_residency == Qwen4NgramResidency::NVME) {
            // Re-open with FILE_FLAG_NO_BUFFERING so NVMe reads bypass the OS file cache (hard-capped RAM).
            // Keep the buffered handle so a read whose sector-rounded tail runs past EOF can fall back.
            xep::fd_t dfd = xep::file_open_read(path.c_str(), /*direct=*/true);
            if (dfd != xep::kInvalidFd) {
                fd_buf_ = fd_;
                fd_ = dfd;
                use_o_direct_ = true;
            } else {
                use_o_direct_ = false;
            }
            // Direct-mapped sharded row cache that fills the cache_mb budget (8 B key + row per slot). The slot count is a
            // multiple of kNumCacheShards, bounded to [2^16, 2^24] for tiny and huge budgets.
            const size_t raw_slots = (cache_mb << 20) / (row_bytes + sizeof(uint64_t));
            cache_slots_ = std::clamp<size_t>(raw_slots / kNumCacheShards * kNumCacheShards, size_t{1} << 16, size_t{1} << 24);
            cache_keys_.assign(cache_slots_, UINT64_MAX);
            cache_vals_.assign(cache_slots_ * (size_t)row_bytes, 0);
            double cache_actual_mb = (double)(cache_keys_.size() * 8 + cache_vals_.size()) / (1024.0 * 1024.0);
            residency_mode_label_ = "nvme";
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=nvme, o_direct=%s, cache=%.0f MiB / %zu slots)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows, use_o_direct_ ? "yes" : "fallback-pread",
                         cache_actual_mb, cache_slots_);
            return;
        }

        mapped_size_ = (size_t)expected_bytes;
        mapped_ = xep::file_mmap_read(fd_, mapped_size_);
        if (mapped_ == nullptr) {
            close();
            throw std::runtime_error("Qwen4NgramTable: mmap failed for " + path);
        }
        data_ = static_cast<const uint8_t*>(mapped_) + kDataOffset;

        if (active_residency == Qwen4NgramResidency::MMAP) {
            // Demand-paged low-RAM mapping: MADV_RANDOM only, no prefault, no lock.
            xep::file_advise_random(mapped_, mapped_size_);
            residency_mode_label_ = "mmap-demand";
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=mmap-demand, mlock=no)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows);
            return;
        }

        // Full RAM residency. On Linux this raises RLIMIT_MEMLOCK, pins the mapping with mlock and
        // enables huge pages; on Windows VirtualLock pins as far as the working set allows. A failed
        // lock degrades to demand paging; the table is still correct.
        const bool force_prefault = (std::getenv("XE_FORCE_RAM_PREFAULT") != nullptr);
        double mlock_limit_gib = -1.0;

        if (!force_prefault && xep::mem_lock_range(mapped_, mapped_size_, &mlock_limit_gib)) {
            mlocked_ = true;
            mlocked_bytes_ = mapped_size_;
            residency_mode_label_ = "ram-pinned";
            std::fprintf(stderr, "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=ram-pinned, mlock=yes)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows);
            return;
        }

        if (!force_prefault) {
            active_residency = Qwen4NgramResidency::MMAP;
            xep::file_advise_random(mapped_, mapped_size_);
            residency_mode_label_ = "mmap-fast";
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=mmap-fast, mlock=no-rlimit[%.2f GiB]; "
                         "%s)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows, mlock_limit_gib, xep::kMlockHint);
            return;
        }

        // Explicit XE_FORCE_RAM_PREFAULT=1 fallback (no huge pages when unpinned): touch one byte per page.
        xep::file_advise_willneed(mapped_, mapped_size_);
        const int n_thr = 8;
        std::vector<std::thread> workers;
        size_t chunk = (mapped_size_ + n_thr - 1) / n_thr;
        volatile uint64_t sink = 0;
        std::array<uint64_t, 8> accs{};
        for (int t = 0; t < n_thr; ++t) {
            size_t b0 = (size_t)t * chunk;
            size_t b1 = std::min(mapped_size_, b0 + chunk);
            workers.emplace_back([this, b0, b1, t, &accs]() {
                const uint8_t* p = static_cast<const uint8_t*>(mapped_);
                uint64_t s = 0;
                for (size_t off = b0; off < b1; off += 4096) s += p[off];
                accs[t] = s;
            });
        }
        for (auto& w : workers) w.join();
        for (uint64_t a : accs) sink ^= a;
        (void)sink;
        residency_mode_label_ = "ram-prefault";
        std::fprintf(stderr, "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=ram-prefault, mlock=no-rlimit)\n",
                     path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                     (unsigned long long)num_rows);
    }

    inline void hash_at(const int32_t* tok_hist, int pos, uint64_t out_rows[kMaxHeads]) const {
        int64_t t0 = (int64_t)tok_hist[pos];
        int64_t t1 = (pos >= 1) ? (int64_t)tok_hist[pos - 1] : eos_token_id;
        int64_t t2 = (pos >= 2) ? (int64_t)tok_hist[pos - 2] : eos_token_id;
        if (t1 == eos_token_id) {
            t2 = eos_token_id;
        }
        uint64_t b2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
        uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * multipliers[2]));
        const int hpn = (int)heads_per_ngram;
        for (int h = 0; h < hpn; ++h) out_rows[h] = (b2 % vocab_sizes[h]) + offsets[h];
        for (int h = hpn; h < (int)num_heads; ++h) out_rows[h] = (b3 % vocab_sizes[h]) + offsets[h];
    }

    // INT8_ROW128: q[i] * bf16_scale, then round-to-nearest-even BF16.
    // bits += 0x7FFF + ((bits >> 16) & 1); bf16 = bits >> 16. Matches f32_to_bf16_rn
    // for every scale bit pattern and every int8 code (subnormals, signed zero, inf, NaN).
    static inline void decode_int8_row_to_bf16_scalar(const uint8_t* src, uint16_t* dst, int hd) {
        uint16_t sb;
        std::memcpy(&sb, src + hd, 2);
        const float sc = bf16_to_f32(sb);
        const int8_t* q = reinterpret_cast<const int8_t*>(src);
        for (int i = 0; i < hd; ++i) dst[i] = f32_to_bf16_rn((float)q[i] * sc);
    }

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((noinline, target("avx512f")))
    static void decode_int8_row_to_bf16_avx512(const uint8_t* src, uint16_t* dst, int hd) {
        uint16_t sb;
        std::memcpy(&sb, src + hd, 2);
        const float sc = bf16_to_f32(sb);
        const int8_t* q = reinterpret_cast<const int8_t*>(src);
        int i = 0;
        const __m512 scv = _mm512_set1_ps(sc);
        const __m512i rnd = _mm512_set1_epi32(0x7FFF);
        const __m512i one = _mm512_set1_epi32(1);
        for (; i + 16 <= hd; i += 16) {
            const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i));
            const __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b8));
            const __m512i bits0 = _mm512_castps_si512(_mm512_mul_ps(qf, scv));
            const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits0, 16), one);
            const __m512i bits = _mm512_add_epi32(bits0, _mm512_add_epi32(rnd, lsb));
            const __m256i packed = _mm512_cvtusepi32_epi16(_mm512_srli_epi32(bits, 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
        }
        for (; i < hd; ++i) dst[i] = f32_to_bf16_rn((float)q[i] * sc);
    }

    __attribute__((noinline, target("avx2")))
    static void decode_int8_row_to_bf16_avx2(const uint8_t* src, uint16_t* dst, int hd) {
        uint16_t sb;
        std::memcpy(&sb, src + hd, 2);
        const float sc = bf16_to_f32(sb);
        const int8_t* q = reinterpret_cast<const int8_t*>(src);
        int i = 0;
        const __m256 scv = _mm256_set1_ps(sc);
        const __m256i rnd = _mm256_set1_epi32(0x7FFF);
        const __m256i one = _mm256_set1_epi32(1);
        // Pack the low 16 bits of eight u32 lanes into eight contiguous u16s.
        const __m256i shuf = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
        for (; i + 8 <= hd; i += 8) {
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            const __m256i bits0 = _mm256_castps_si256(_mm256_mul_ps(qf, scv));
            const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits0, 16), one);
            const __m256i bits = _mm256_add_epi32(bits0, _mm256_add_epi32(rnd, lsb));
            const __m256i hi = _mm256_srli_epi32(bits, 16);
            const __m256i packed = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(hi, shuf), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(packed));
        }
        for (; i < hd; ++i) dst[i] = f32_to_bf16_rn((float)q[i] * sc);
    }

    using DecodeInt8Fn = void(*)(const uint8_t*, uint16_t*, int);
    static inline DecodeInt8Fn select_decode_int8_fn() {
        const char* force_sc = std::getenv("XE_PLE_SCALAR");
        if (force_sc && std::atoi(force_sc) != 0) return &decode_int8_row_to_bf16_scalar;
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return &decode_int8_row_to_bf16_avx512;
        if (__builtin_cpu_supports("avx2"))    return &decode_int8_row_to_bf16_avx2;
        return &decode_int8_row_to_bf16_scalar;
    }

    static inline const char* active_int8_isa_name() {
        const DecodeInt8Fn fn = select_decode_int8_fn();
        if (fn == &decode_int8_row_to_bf16_avx512) return "avx512";
        if (fn == &decode_int8_row_to_bf16_avx2)   return "avx2";
        return "scalar";
    }
#else
    static inline const char* active_int8_isa_name() { return "scalar"; }
#endif

    static inline void decode_int8_row_to_bf16(const uint8_t* src, uint16_t* dst, int hd) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        static const DecodeInt8Fn fn = select_decode_int8_fn();
        fn(src, dst, hd);
#else
        decode_int8_row_to_bf16_scalar(src, dst, hd);
#endif
    }

    // Decodes one head row (`head_dim` BF16 values) from `row_bytes` raw bytes.
    inline void decode_raw_to_bf16(const uint8_t* src, uint16_t* dst) const {
        const int hd = (int)head_dim;
        if (format == Qwen4NgramFormat::BF16) {
            std::memcpy(dst, src, (size_t)hd * 2);
        } else if (format == Qwen4NgramFormat::INT8_ROW128) {
            decode_int8_row_to_bf16(src, dst, hd);
        } else if (format == Qwen4NgramFormat::INT4_HAD128_ROW128) {
            uint16_t sb;
            std::memcpy(&sb, src + 64, 2);
            float sc = bf16_to_f32(sb);
            for (int i = 0; i < 64; ++i) {
                uint8_t pk = src[i];
                int q0 = (int)(pk & 0x0Fu) - 8;
                int q1 = (int)(pk >> 4) - 8;
                dst[2 * i + 0] = f32_to_bf16_rn((float)q0 * sc);
                dst[2 * i + 1] = f32_to_bf16_rn((float)q1 * sc);
            }
        } else {
            // Format 3: LM4 (head_dim / 2 B/row -> L1 BF16 LUT decode, 0 float ops!)
            for (int i = 0; i < hd / 2; ++i) {
                uint8_t pk = src[i];
                dst[2 * i + 0] = lm4_lut_bf16[pk & 0x0Fu];
                dst[2 * i + 1] = lm4_lut_bf16[pk >> 4];
            }
        }
    }

    inline void decode_row_to_bf16(uint64_t row_id, uint16_t* dst) const {
        if (active_residency != Qwen4NgramResidency::NVME) {
            decode_raw_to_bf16(data_ + row_id * (uint64_t)row_bytes, dst);
            return;
        }
        if (cache_decode(row_id, dst)) return;
        // Cache miss: aligned O_DIRECT pread outside any lock
        const uint64_t off = row_offset(row_id);
        const uint64_t base = page_down(off);
        const size_t need = (size_t)(off - base) + row_bytes;
        alignas(kIoPage) uint8_t io_buf[kMaxSpan];
        read_span(base, need, io_buf);
        const uint8_t* raw = io_buf + (off - base);
        cache_store(row_id, raw);
        decode_raw_to_bf16(raw, dst);
    }

    // NVMe row cache introspection (0 outside NVMe residency).
    size_t cache_slots() const { return cache_slots_; }
    size_t cache_bytes() const { return cache_keys_.size() * sizeof(uint64_t) + cache_vals_.size(); }
    uint64_t nvme_reads() const { return nvme_reads_.load(std::memory_order_relaxed); }   // preads since load()
    uint64_t table_bytes() const { return table_bytes_; }
    const std::string& residency_mode_label() const { return residency_mode_label_; }

    // Gather M consecutive tokens starting at `pos0` inside `tok_hist` -> `dst_bf16 [M, num_heads * head_dim]`
    // (== [M, ple_embed_dim]; 16 x 128 = 2048 for Qwen4-35B-A3B, 16 x 160 = 2560 for Flash-Next).
    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16) const {
        if (M <= 0) return;
        const int nh = (int)num_heads;
        const int hd = (int)head_dim;
        const size_t row_w = (size_t)nh * hd;
        // Fast path: <= 16 tokens resident in RAM, no worker hand-off.
        if (M <= 16 && active_residency == Qwen4NgramResidency::RAM) {
            uint64_t rows[kMaxHeads];
            for (int m = 0; m < M; ++m) {
                hash_at(tok_hist, pos0 + m, rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) {
                    decode_row_to_bf16(rows[h], out_row + (size_t)h * hd);
                }
            }
            return;
        }
        // Persistent worker pool (zero per-token std::thread creation!):
        // Parallelizes all M*num_heads lookups concurrently across persistent workers so even cold
        // demand-mmap or O_DIRECT NVMe reads run at full queue depth (~0.1-0.4 ms instead of ~1-50 ms).
        auto& pool = worker_pool();
        if (M <= 16) {
            std::array<uint64_t, 16 * kMaxHeads> rows_buf{};
            for (int m = 0; m < M; ++m) {
                hash_at(tok_hist, pos0 + m, rows_buf.data() + (size_t)m * nh);
            }
            const int total_h = M * nh;
            const int n_chunks = std::min(pool.size(), total_h);
            const int per = (total_h + n_chunks - 1) / n_chunks;
            pool.parallel_for(n_chunks, [this, &rows_buf, dst_bf16, total_h, per, hd](int c) {
                const int i0 = c * per;
                const int i1 = std::min(total_h, i0 + per);
                for (int idx = i0; idx < i1; ++idx) {
                    decode_row_to_bf16(rows_buf[(size_t)idx], dst_bf16 + (size_t)idx * hd);
                }
            });
            return;
        }
        if (active_residency == Qwen4NgramResidency::NVME) {
            gather_nvme_prefill(tok_hist, pos0, M, dst_bf16);
            return;
        }
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [this, tok_hist, pos0, M, dst_bf16, per, nh, row_w, hd](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[kMaxHeads];
            for (int m = m0; m < m1; ++m) {
                hash_at(tok_hist, pos0 + m, rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) {
                    decode_row_to_bf16(rows[h], out_row + (size_t)h * hd);
                }
            }
        });
    }

    // M independent positions (one history pointer and one position each). Output is
    // [M, num_heads * head_dim], bit-identical to M calls of gather_batch(hist, pos, 1, ...).
    // Up to 8 rows resident in RAM decode on the calling thread, since waking the pool costs more than the rows.
    // Otherwise M > 1 is a single worker-pool dispatch over every head row.
    void gather_multi_positions(const int32_t* const* tok_hists, const int* positions,
                                int M, uint16_t* dst_bf16) const {
        if (M <= 0) return;
        if (M == 1 || (M <= 8 && active_residency == Qwen4NgramResidency::RAM)) {
            const size_t row_w = (size_t)num_heads * head_dim;
            for (int m = 0; m < M; ++m) gather_batch(tok_hists[m], positions[m], 1, dst_bf16 + (size_t)m * row_w);
            return;
        }
        const int nh = (int)num_heads;
        const int hd = (int)head_dim;
        const int total_h = M * nh;
        if (total_h <= 0) return;
        constexpr int kStack = 32 * kMaxHeads;
        uint64_t stack_rows[kStack];
        std::vector<uint64_t> heap_rows;
        uint64_t* rows = stack_rows;
        if (total_h > kStack) {
            heap_rows.resize((size_t)total_h);
            rows = heap_rows.data();
        }
        for (int m = 0; m < M; ++m) hash_at(tok_hists[m], positions[m], rows + (size_t)m * (size_t)nh);
        auto& pool = worker_pool();
        const int n_chunks = std::min(pool.size(), total_h);
        const int per = (total_h + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [this, rows, dst_bf16, total_h, per, hd](int c) {
            const int i0 = c * per;
            const int i1 = std::min(total_h, i0 + per);
            for (int idx = i0; idx < i1; ++idx) {
                decode_row_to_bf16(rows[idx], dst_bf16 + (size_t)idx * (size_t)hd);
            }
        });
    }

    // Parallel prefill gather: fills dst_emb [M, H], dst_pos [M], and dst_ple [M, ple_dim] in one worker-pool pass.
    void gather_batch_with_embeds(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_ple,
                                  const uint16_t* embed_table, int hidden_size,
                                  uint16_t* dst_emb, int* dst_pos) const {
        if (M <= 0) return;
        const size_t H = (size_t)hidden_size;
        auto& pool = worker_pool();
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        if (active_residency == Qwen4NgramResidency::NVME) {
            pool.parallel_for(n_chunks, [tok_hist, pos0, M, embed_table, H, dst_emb, dst_pos, per](int c) {
                const int m0 = c * per;
                const int m1 = std::min(M, m0 + per);
                for (int m = m0; m < m1; ++m) {
                    const int pos = pos0 + m;
                    const int tid = tok_hist[pos];
                    std::memcpy(dst_emb + (size_t)m * H, embed_table + (size_t)tid * H, H * 2);
                    dst_pos[m] = pos;
                }
            });
            gather_nvme_prefill(tok_hist, pos0, M, dst_ple);
            return;
        }
        const int nh = (int)num_heads;
        const int hd = (int)head_dim;
        const size_t row_w = (size_t)nh * hd;
        pool.parallel_for(n_chunks, [this, tok_hist, pos0, M, dst_ple, embed_table, H, dst_emb, dst_pos, per, nh, row_w, hd](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[kMaxHeads];
            for (int m = m0; m < m1; ++m) {
                const int pos = pos0 + m;
                const int tid = tok_hist[pos];
                std::memcpy(dst_emb + (size_t)m * H, embed_table + (size_t)tid * H, H * 2);
                dst_pos[m] = pos;
                hash_at(tok_hist, pos, rows);
                uint16_t* out_row = dst_ple + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) {
                    decode_row_to_bf16(rows[h], out_row + (size_t)h * hd);
                }
            }
        });
    }

private:
    static constexpr size_t kIoPage = 4096;
    static constexpr size_t kMaxSpan = 2 * kIoPage;   // a row (<= 320 B) crosses at most one page boundary

    static uint64_t page_down(uint64_t v) { return v & ~(uint64_t)(kIoPage - 1); }
    static uint64_t page_up(uint64_t v) { return page_down(v + kIoPage - 1); }
    uint64_t row_offset(uint64_t row_id) const { return kDataOffset + row_id * (uint64_t)row_bytes; }

    // Lemire fastrange takes the HIGH bits of the Fibonacci hash, so the full 64-bit product goes in (no pre-shift).
    // Result is < cache_slots_; a slot always maps to the same shard lock.
    static uint64_t mul_hi_u64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && defined(_M_X64)
        uint64_t hi = 0;
        _umul128(a, b, &hi);
        return hi;
#else
        return (uint64_t)(((__uint128_t)a * b) >> 64);
#endif
    }
    size_t cache_slot(uint64_t row_id) const {
        const uint64_t h = row_id * 0x9E3779B97F4A7C15ULL;
        return (size_t)mul_hi_u64(h, (uint64_t)cache_slots_);
    }

    bool cache_decode(uint64_t row_id, uint16_t* dst) const {
        const size_t slot = cache_slot(row_id);
        std::lock_guard<std::mutex> lk(cache_mu_[slot & (kNumCacheShards - 1)]);
        if (cache_keys_[slot] != row_id) return false;
        decode_raw_to_bf16(cache_vals_.data() + slot * (size_t)row_bytes, dst);
        return true;
    }

    void cache_store(uint64_t row_id, const uint8_t* raw) const {
        const size_t slot = cache_slot(row_id);
        std::lock_guard<std::mutex> lk(cache_mu_[slot & (kNumCacheShards - 1)]);
        cache_keys_[slot] = row_id;
        std::memcpy(cache_vals_.data() + slot * (size_t)row_bytes, raw, row_bytes);
    }

    // One pread of the whole pages covering `need` bytes at page-aligned `base`. The last page of the file may be short.
    void read_span(uint64_t base, size_t need, uint8_t* io_buf) const {
        const size_t want = (size_t)page_up(need);
        long long got = xep::file_pread(fd_, io_buf, want, base);
        if ((got < 0 || got < (long long)need) && fd_buf_ != xep::kInvalidFd) {
            // Unbuffered reads require sector-aligned lengths; the sector-rounded tail can cross EOF
            // on tables whose data section is not 4 KiB-multiple. A buffered read serves those bytes.
            const long long b = xep::file_pread(fd_buf_, io_buf, want, base);
            if (b > got) got = b;
        }
        if (got < (long long)need) {
            throw std::runtime_error("Qwen4NgramTable: NVMe pread failed (got=" + std::to_string(got) + ", need=" +
                                     std::to_string(need) + ", errno=" + std::to_string(got < 0 ? errno : 0) + ")");
        }
        nvme_reads_.fetch_add(1, std::memory_order_relaxed);
    }

    // Prefill gather under NVMe residency. Hits decode in place. Misses are sorted by row id (= file offset), rows that
    // share a 4 KiB page share one pread, and every occurrence decodes straight from that read buffer. The batch never
    // reads back its own cache inserts, so an eviction mid-batch cannot change the output.
    void gather_nvme_prefill(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16) const {
        constexpr uint64_t kHit = UINT64_MAX;
        const int nh = (int)num_heads;
        const size_t hd = head_dim;
        std::vector<uint64_t> rows((size_t)M * nh);
        auto& pool = worker_pool();
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int c) {
            const int m1 = std::min(M, (c + 1) * per);
            for (int m = c * per; m < m1; ++m) {
                const size_t first = (size_t)m * nh;
                uint64_t r[kMaxHeads];
                hash_at(tok_hist, pos0 + m, r);
                for (int h = 0; h < nh; ++h) rows[first + h] = cache_decode(r[h], dst_bf16 + (first + h) * hd) ? kHit : r[h];
            }
        });

        std::vector<std::pair<uint64_t, size_t>> miss;   // (row id, output row index), sorted by file offset
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i] != kHit) miss.emplace_back(rows[i], i);
        std::sort(miss.begin(), miss.end());

        struct Span { uint64_t base; size_t need, begin, end; };   // one pread serving miss[begin, end)
        std::vector<Span> spans;
        for (size_t i = 0; i < miss.size(); ++i) {
            const uint64_t off = row_offset(miss[i].first);
            const uint64_t row_end = off + row_bytes;
            if (!spans.empty()) {
                Span& s = spans.back();
                if (off < s.base + page_up(s.need) && row_end <= s.base + kMaxSpan) {
                    s.need = (size_t)(row_end - s.base);
                    s.end = i + 1;
                    continue;
                }
            }
            spans.push_back({page_down(off), (size_t)(row_end - page_down(off)), i, i + 1});
        }

        // Workers claim spans in offset order. With pool.size() reads in flight the issue order is only approximately ascending.
        pool.parallel_for((int)spans.size(), [&](int k) {
            const Span& s = spans[(size_t)k];
            alignas(kIoPage) uint8_t io_buf[kMaxSpan];
            read_span(s.base, s.need, io_buf);
            for (size_t i = s.begin; i < s.end; ++i) {
                const uint8_t* raw = io_buf + (row_offset(miss[i].first) - s.base);
                decode_raw_to_bf16(raw, dst_bf16 + miss[i].second * hd);
                if (i == s.begin || miss[i].first != miss[i - 1].first) cache_store(miss[i].first, raw);
            }
        });
    }

    static NgramWorkerPool& worker_pool() {
        static NgramWorkerPool pool(ngram_worker_thread_count());
        return pool;
    }
    xep::fd_t fd_ = xep::kInvalidFd;
    xep::fd_t fd_buf_ = xep::kInvalidFd;
    void* mapped_ = nullptr;
    size_t mapped_size_ = 0;
    const uint8_t* data_ = nullptr;
    bool mlocked_ = false;
    size_t mlocked_bytes_ = 0;
    bool use_o_direct_ = false;
    size_t cache_slots_ = 0;
    uint64_t table_bytes_ = 0;
    std::string residency_mode_label_ = "none";
    mutable std::vector<uint64_t> cache_keys_;
    mutable std::vector<uint8_t> cache_vals_;
    mutable std::array<std::mutex, kNumCacheShards> cache_mu_;
    mutable std::atomic<uint64_t> nvme_reads_{0};
};

} // namespace xe2
