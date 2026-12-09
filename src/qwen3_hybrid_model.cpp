// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen3_hybrid_model.hpp"
#include "host_util.hpp"
#include "loader_common.hpp"
#include "vram_reserve.hpp"
#include "qwen4_model.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "qwen4_topk_merge.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace xe2 {

namespace {

uint16_t* row_ptr(void* base, int row, int width) {
    return static_cast<uint16_t*>(base) + (size_t)row * width;
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct StagingBuf {
    L0Runtime& l0;
    SafetensorsStore::H2DStream& stream;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& l0_, size_t init_cap, SafetensorsStore::H2DStream& stream_) : l0(l0_), stream(stream_), cap(init_cap) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(cap, 64));
    }
    void ensure(size_t need) {
        if (need <= cap) return;
        ptr = static_cast<uint8_t*>(l0.alloc_host(need, 64));
        cap = need;
    }
};

void* upload_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems,
                  SafetensorsStore::H2DStream* stream = nullptr) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 2) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (stream) stream->upload(st, tv, dev);
    else st.h2d_from_tensor(l0, tv, dev);
    return dev;
}

// BF16 device buffer from a BF16 or F32 tensor. Qwen3.5-0.8B/2B/4B/9B store the GDN output norm weight
// (linear_attn.norm.weight) in F32 (mamba_ssm_dtype=float32), Qwen3.8-27B in BF16; the kernels read BF16.
// F32 is rounded to nearest even, the same value a BF16 export of the checkpoint would hold.
void* upload_as_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (tv.dtype == "BF16") return upload_bf16(l0, st, name, expected_elems);
    if (tv.dtype != "F32") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16 or F32, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 4) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    std::vector<uint16_t> tmp(expected_elems);
    for (size_t i = 0; i < expected_elems; ++i) {
        float f;
        std::memcpy(&f, tv.data + i * 4, 4);
        if (!std::isfinite(f)) throw std::runtime_error("Fail-closed non-finite value in " + name);
        tmp[i] = f32_to_bf16_rn(f);
    }
    void* dev = l0.alloc_device(expected_elems * 2, 64);
    l0.h2d(dev, tmp.data(), expected_elems * 2);
    l0.sync();
    return dev;
}

// Uploads the given row ranges of a row-major [total_rows, row_elems] BF16 tensor, concatenated in order.
void* upload_bf16_rows(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                       size_t total_rows, size_t row_elems, const std::vector<Q3Range>& rows) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16" || tv.nbytes != total_rows * row_elems * 2) {
        throw std::runtime_error("Fail-closed dtype/size mismatch for " + name + " (expected BF16)");
    }
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
    std::vector<uint16_t> buf;
    for (const auto& r : rows) {
        buf.insert(buf.end(), src + (size_t)r.begin * row_elems, src + (size_t)(r.begin + r.count) * row_elems);
    }
    void* dev = l0.alloc_device(buf.size() * 2, 64);
    l0.h2d(dev, buf.data(), buf.size() * 2);
    l0.sync();
    return dev;
}

// FP32 device copy of elements `part` of a [total] FP32/BF16 vector.
void* upload_f32_range(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                       size_t total, const Q3Range& part) {
    const auto& tv = st.get(name);
    std::vector<float> tmp((size_t)part.count);
    if (tv.dtype == "F32" && tv.nbytes == total * 4) {
        std::memcpy(tmp.data(), tv.data + (size_t)part.begin * 4, tmp.size() * 4);
    } else if (tv.dtype == "BF16" && tv.nbytes == total * 2) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32_host(src[(size_t)part.begin + i]);
    } else {
        throw std::runtime_error("Fail-closed dtype/size mismatch for " + name);
    }
    void* dev = l0.alloc_device(tmp.size() * sizeof(float), 64);
    l0.h2d(dev, tmp.data(), tmp.size() * sizeof(float));
    l0.sync();
    return dev;
}

struct Q3ModMeta {
    int N = 0;
    int K = 0;
    int had_block = 128;
    int bits = 4;
    bool has_bias_corr = false;
};

static std::string strip_model_prefix(const std::string& pfx) {
    if (pfx.rfind("model.language_model.", 0) == 0) return pfx.substr(21);
    if (pfx.rfind("model.", 0) == 0) return pfx.substr(6);
    return pfx;
}

// Loads the side-by-side concatenation of `prefixes` ([K inputs] x [expected_N outputs]). A TP rank keeps only the
// output columns `cols` (empty = all) or the input slice `k_slice` (count 0 = all); only the rank that owns input 0
// keeps bias_corr, so the all-reduce adds it once.
Q3PackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                                 const std::vector<std::string>& prefixes, int default_had_block,
                                 int expected_K, int expected_N, int default_bits,
                                 const std::unordered_map<std::string, Q3ModMeta>& manifest,
                                 std::vector<Q3Range> cols = {}, Q3Range k_slice = {}) {
    int K = expected_K;
    int N_tot = 0;
    int bits = -1;
    int had_block = -1;
    bool any_bc = false;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
        const TensorView* bc;
        int N;
    };
    std::vector<Part> parts;
    for (const auto& pfx : prefixes) {
        std::string mkey = strip_model_prefix(pfx);
        int part_bits = default_bits;
        int part_hb = default_had_block;
        const Q3ModMeta* meta = nullptr;
        auto it = manifest.find(mkey);
        if (it != manifest.end()) {
            meta = &it->second;
            part_bits = meta->bits;
            part_hb = meta->had_block;
            if (meta->K != expected_K) {
                throw std::runtime_error("Fail-closed manifest K mismatch for " + pfx);
            }
        } else if (default_bits == 0) {
            throw std::runtime_error("Fail-closed xebit_mixed/1 missing quantized_modules entry for " + mkey);
        }
        if (part_bits != 3 && part_bits != 4) {
            throw std::runtime_error("Fail-closed unsupported bits=" + std::to_string(part_bits) + " for " + pfx);
        }
        if (bits < 0) bits = part_bits;
        else if (bits != part_bits) {
            throw std::runtime_error("Fail-closed mixed bit-width inside fused projection group at " + pfx);
        }
        if (had_block < 0) had_block = part_hb;
        else if (had_block != part_hb) {
            throw std::runtime_error("Fail-closed mismatched had_block inside fused projection group at " + pfx);
        }
        if (K % had_block != 0 || K % 64 != 0) {
            throw std::runtime_error("Fail-closed K not divisible by had_block/64 for " + pfx);
        }

        const auto& q = st.get(pfx + ".q_pack");
        const auto& u = st.get(pfx + ".u_pack");
        const auto& d = st.get(pfx + ".d_row");
        if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0) {
            throw std::runtime_error("Fail-closed invalid q_pack format for " + pfx);
        }
        int pn = (int)q.shape[1];
        if (meta && meta->N != pn) {
            throw std::runtime_error("Fail-closed manifest N mismatch for " + pfx);
        }
        if (pn < 16 || (pn % 16 != 0)) {
            throw std::runtime_error("Fail-closed N must be >= 16 and divisible by 16 for " + pfx);
        }
        int q_rows_exp = (bits == 3) ? (3 * (K / 32)) : (K / 8);
        check_tensor(q, pfx + ".q_pack", "I32", {q_rows_exp, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {K / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});

        bool has_bc = st.has(pfx + ".bias_corr");
        if (meta && meta->has_bias_corr != has_bc) {
            throw std::runtime_error("Fail-closed manifest bias_corr mismatch for " + pfx);
        }
        const TensorView* bc = nullptr;
        if (has_bc) {
            bc = &st.get(pfx + ".bias_corr");
            check_tensor(*bc, pfx + ".bias_corr", "F32", {pn});
            any_bc = true;
        }
        N_tot += pn;
        parts.push_back({&q, &u, &d, bc, pn});
    }
    if (N_tot != expected_N) {
        throw std::runtime_error("Fail-closed N mismatch in " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) +
                                 ", got " + std::to_string(N_tot));
    }

    if (k_slice.count == 0) k_slice = {0, K};
    if (cols.empty()) cols = {{0, N_tot}};
    // Block Hadamard rotation: a K slice is only self-contained when it is aligned to the block.
    if (k_slice.count != K && (k_slice.begin % 128 != 0 || k_slice.count % 128 != 0)) {
        throw std::runtime_error("Fail-closed K slice is not 128-aligned for " + prefixes[0]);
    }
    const int n_out = q3_range_total(cols);
    if (n_out % 16 != 0) throw std::runtime_error("Fail-closed sliced N is not divisible by 16 for " + prefixes[0]);
    const bool whole = (k_slice.begin == 0 && k_slice.count == K && cols.size() == 1 && n_out == N_tot);
    const bool keep_bc = any_bc && k_slice.begin == 0;

    const int q_row0 = (bits == 3) ? (3 * (k_slice.begin / 32)) : (k_slice.begin / 8);
    const int q_rows = (bits == 3) ? (3 * (k_slice.count / 32)) : (k_slice.count / 8);
    const int u_row0 = k_slice.begin / 64;
    const int u_rows = k_slice.count / 64;
    size_t q_bytes = (size_t)q_rows * n_out * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * n_out * sizeof(int16_t);
    size_t d_bytes = (size_t)n_out * sizeof(float);

    Q3PackedLinear out;
    out.K = k_slice.count;
    out.N = n_out;
    out.had_block = had_block;
    out.bits = bits;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    if (keep_bc) out.bias_corr = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1 && whole) {
        stage.stream.upload(st, *parts[0].q, out.q_pack);
        stage.stream.upload(st, *parts[0].u, out.u_pack);
        stage.stream.upload(st, *parts[0].d, out.d_row);
        if (keep_bc) stage.stream.upload(st, *parts[0].bc, out.bias_corr);
        return out;
    }

    size_t stage_bytes = q_bytes + u_bytes + d_bytes + (keep_bc ? d_bytes : 0);
    stage.ensure(stage_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);
    float*   b_dst = keep_bc ? reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes + d_bytes) : nullptr;
    if (keep_bc) std::memset(b_dst, 0, d_bytes);

    // Copies rows [row0, row0 + rows) of the selected columns out of the concatenated parts.
    auto copy = [&](auto* dst, int row0, int rows, auto tensor_of) {
        using T = std::remove_reference_t<decltype(*dst)>;
        for (int r = 0; r < rows; ++r) {
            int out_col = 0;
            for (const auto& c : cols) {
                int base = 0;
                for (const auto& pt : parts) {
                    const int lo = std::max(c.begin, base), hi = std::min(c.begin + c.count, base + pt.N);
                    const TensorView* tv = tensor_of(pt);
                    if (hi > lo && tv != nullptr) {
                        std::memcpy(dst + (size_t)r * n_out + out_col + (lo - c.begin),
                                    reinterpret_cast<const T*>(tv->data) + (size_t)(row0 + r) * pt.N + (lo - base),
                                    (size_t)(hi - lo) * sizeof(T));
                    }
                    base += pt.N;
                }
                out_col += c.count;
            }
        }
    };
    copy(q_dst, q_row0, q_rows, [](const Part& pt) { return pt.q; });
    copy(u_dst, u_row0, u_rows, [](const Part& pt) { return pt.u; });
    copy(d_dst, 0, 1, [](const Part& pt) { return pt.d; });
    if (keep_bc) copy(b_dst, 0, 1, [](const Part& pt) { return pt.bc; });

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    if (keep_bc) l0.h2d(out.bias_corr, b_dst, d_bytes);
    l0.sync();
    return out;
}

inline uint16_t f16_to_bf16_host(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t frac = (uint32_t)h & 0x03FFu;
    uint32_t f32_bits;
    if (exp == 0) {
        if (frac == 0) f32_bits = sign;
        else {
            float v = std::ldexp((float)frac, -24);
            std::memcpy(&f32_bits, &v, 4);
            f32_bits |= sign;
        }
    } else if (exp == 31) {
        f32_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &f32_bits, 4);
    return f32_to_bf16_rn(f);
}

std::vector<uint16_t> read_tv_bf16_2d(const SafetensorsStore& st, const std::string& name,
                                      int64_t exp_r, int64_t exp_c) {
    const auto& tv = st.get(name);
    if (tv.shape.size() != 2 || tv.shape[0] != exp_r || tv.shape[1] != exp_c) {
        throw std::runtime_error("Fail-closed MTP shape mismatch for " + name + " (expected [" +
                                 std::to_string(exp_r) + ", " + std::to_string(exp_c) + "])");
    }
    size_t n = (size_t)exp_r * (size_t)exp_c;
    std::vector<uint16_t> out(n);
    if (tv.dtype == "BF16") {
        if (tv.nbytes != n * 2) throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
        std::memcpy(out.data(), tv.data, n * 2);
    } else if (tv.dtype == "F16") {
        if (tv.nbytes != n * 2) throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_bf16_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed dtype mismatch for MTP weight " + name +
                                 ": expected BF16 or F16, got " + tv.dtype);
    }
    return out;
}

} // namespace

Q3PackedLinear upload_q3_i8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K) {
    Q4Linear lin4 = upload_bf16_rows_as_int8_vnni(l0, rows, N, K);
    Q3PackedLinear out;
    out.q_pack = lin4.q_pack;
    out.d_row = lin4.d_row;
    out.K = lin4.K;
    out.N = lin4.N;
    out.had_block = 0;
    out.bits = 8;
    return out;
}

Qwen3HybridEngine::Qwen3HybridEngine(L0Runtime& l0, const std::string& kernel_dir,
                                     const std::string& model_dir, int max_seq, int prefill_chunk,
                                     Q3KvQuant kv_quant, Q3Shard shard, uint64_t auto_vram_bytes,
                                     const std::string& mtp_weights_path)
    : l0_(l0), max_seq_(max_seq), kv_quant_(kv_quant), shard_(shard), model_dir_(model_dir), mtp_weights_path_(mtp_weights_path) {
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir);
    alloc_scratch_and_kv(prefill_chunk, auto_vram_bytes);
    reset_state();
    if (cfg_.has_mtp && shard_.rank == 0) ensure_lm_head_i8();
    if (shard_.size == 1)
        for (int b = 0; b < 6; ++b) get_or_record_step(1, b, false);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int n_gdn = 0, n_full = 0;
    for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
    std::printf("[qwen3_hybrid] Loaded [%s] %d layers (%d GDN + %d FullAttn, H=%d, I=%d, V=%d [%d..%d %s], max_seq=%d, "
                "kv=%s, prefill_chunk=%d, verify<=%d, gdn_sub=%d, mtp=%d, rank %d/%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                xebit_tier_.c_str(),
                cfg_.num_layers, n_gdn, n_full, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.vocab_size, vocab_.begin, vocab_.begin + vocab_.count,
                (lm_scales_ != nullptr) ? "INT8-W8A16" : "BF16",
                max_seq_, kv_quant_ == Q3KvQuant::Int8 ? "int8" : "bf16",
                max_batch_, max_decode_batch_, wy_sub_, cfg_.has_mtp ? 1 : 0, shard_.rank, shard_.size, ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

Qwen3HybridEngine::~Qwen3HybridEngine() {
    if (!l0_.dma_fault_poisoned_ && commit_seq_ != 0) {
        l0_.wait_submission(commit_seq_);
        commit_seq_ = 0;
    }
}

void Qwen3HybridEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_gdn_ = l0_.load_module(kernel_dir, "qwen3_gdn", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_           = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_res_add_         = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
    const char* pf_env = std::getenv("XE_ATTN_PF");
    const bool use_attn_pf = !(pf_env != nullptr && std::string(pf_env) == "0");
    k_attn_dec_        = l0_.get_kernel(mod_xe2_, use_attn_pf ? "attn_gqa_bf16_d256_pf" : "attn_gqa_bf16_d256");
    k_attn_s2_         = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_        = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_     = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    const char* i8_head = std::getenv("XE_Q3_INT8_HEAD");
    const char* i8_lmh  = std::getenv("XE_INT8_LMH");
    const char* bf16_lmh = std::getenv("XE_BF16_LMH");
    const bool want_i8_head =
        ((i8_head && std::string(i8_head) == "1") || (i8_lmh && i8_lmh[0] != '\0' && std::strcmp(i8_lmh, "0") != 0)) &&
        !(bf16_lmh && bf16_lmh[0] != '\0' && std::strcmp(bf16_lmh, "0") != 0);
    if (want_i8_head) {
        auto mod = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128",
                                   "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_lm_head_i8_ = l0_.get_kernel(mod, "qwen4_i8_lm_head_row_w8a16");
    }
    k_argmax_s1_       = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_       = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_         = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_         = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");

    mod_q4_     = l0_.load_module(kernel_dir, "qwen4_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_128_ = l0_.load_module(kernel_dir, "qwen4_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    // XMX prefill attention and the chunked (WY) GDN recurrence; the Qwen3 and Qwen4 GDN math is the same.
    k_attn_pre_        = l0_.get_kernel(mod_q4_, "qwen4_qsa_xmx_prefill_v2");
    k_gdn_wy_prep_     = l0_.get_kernel(mod_q4_, "qwen4_gdn_wy_prep_c64");
    k_gdn_wy_recur_    = l0_.get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64");
    k_gdn_conv_pre_    = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_prefill_bf16");
    k_gdn_conv_ring_   = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_commit_ring_bf16");
    k_gdn_prep_qkab_   = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_prep_qkab_f32");
    k_gdn_step_m8_     = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_f32");
    if (kv_quant_ == Q3KvQuant::Int8) {
        k_qkv_gate_rope_i8_ = l0_.get_kernel(mod_q4_128_, "qwen4_qkv_gate_norm_rope_store_i8");
        k_attn_dec_i8_      = l0_.get_kernel(mod_q4_128_, "qwen4_attn_gqa_i8_d256");
        k_attn_pre_i8_      = l0_.get_kernel(mod_q4_, "qwen4_qsa_xmx_prefill_v2_i8");
    }
    if (shard_.size > 1) {
        k_top64_s1_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1");
        k_top64_s2_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2");
        k_tp_ar_rows_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_ar_small_rows_bf16");
        k_rs_scatter_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_scatter_rows_bf16");
        k_rs_reduce_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_reduce_rows_bf16");
        k_rs_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_host_pipe_bf16");
        k_ag_rows_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_rows_bf16");
        k_ag_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_host_pipe_bf16");
        k_barrier_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_host");
        k_tp_ar_small_      = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_small_bf16");
        k_tp_ar_scatter_    = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_scatter_bf16");
        k_tp_barrier_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_peer");
        k_tp_ar_reduce_     = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_reduce_bf16");
        k_tp_ar_host_small_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_small_bf16");
        k_tp_ar_host_pipe_  = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_reduce_bf16");
    }

    k_rmsnorm_1pw_          = l0_.get_kernel(mod_gdn_, "qwen3_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_      = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_tap_  = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_tap_bf16");
    k_rmsnorm_1pw_fwht_     = l0_.get_kernel(mod_gdn_, "qwen3_rmsnorm_1pw_fwht128_actq");
    k_add_rmsnorm_1pw_fwht_ = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_fwht128_actq");
    k_gdn_conv_             = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_bf16");
    k_gdn_conv_verify_      = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_verify_bf16");
    k_gdn_step_             = l0_.get_kernel(mod_gdn_, "qwen3_gdn_step_f32");
    k_gdn_norm_gate_        = l0_.get_kernel(mod_gdn_, "qwen3_gdn_norm_gate_bf16");
    k_gdn_norm_gate_fwht_   = l0_.get_kernel(mod_gdn_, "qwen3_gdn_norm_gate_fwht128_actq");
    k_qkv_gate_rope_        = l0_.get_kernel(mod_gdn_, "qwen3_qkv_gate_norm_rope_store_bf16");
    k_attn_gate_mul_        = l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_bf16");
    k_attn_gate_mul_fwht_   = l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_fwht128_actq");
    k_silu_mul_fwht_        = l0_.get_kernel(mod_gdn_, "qwen3_silu_mul_fwht128_actq");

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq");
    k_fwht64_actq_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq");
    k_fwht128_actq16_ = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_  = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m8_sk8_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk8_wgn1");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk8_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk8_wgn1");
    k_dpas_m32_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m32_sk4");
    k_dpas_m32_sk8_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m32_sk8_wgn1");
    k_dpas_m32_sk4_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");
    k_dpas_m256_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m256_n256");
    mod_x3_dec_ = l0_.load_module(kernel_dir, "xebit3_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_x3_xmx_ = l0_.load_module(kernel_dir, "xebit3_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    k_x3_dec128_m1_    = l0_.get_kernel(mod_x3_dec_, "xebit3_decode_fused_m1");
    k_x3_dec64_m1_     = l0_.get_kernel(mod_x3_dec_, "xebit3_decode_fused_had64_m1");
    k_x3_dpas_m8_128_      = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m8_sk4");
    k_x3_dpas_m8_sk8_128_  = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m8_sk8_wgn1");
    k_x3_dpas_m16_128_     = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m16_sk4");
    k_x3_dpas_m16_sk8_128_ = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m16_sk8_wgn1");
    k_x3_dpas_m32_128_     = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m32_sk8_128_ = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m32_sk8_wgn1");
    use_sk8_wgn1_ = !env_flag_on("XE_NO_SK8_WGN1");
    k_x3_dpas_m32_     = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m64_     = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m64_n16_wg16");
    k_x3_dpas_m128_wg8_= l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m128_n16_wg8");
    k_x3_dpas_m128_    = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m128_n16");
    k_x3_dpas_m256_    = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m256_n256");

    if (shard_.rank == 0) {
        k_actq8_rows_      = l0_.get_kernel(mod_q4_128_, "qwen4_actq8_rows");
        k_lm_head_i8_vnni_ = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
        mod_q4df_          = l0_.load_module(kernel_dir, "qwen4_dflash2",
                                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_q4df_128_      = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128",
                                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        mod_i8_tiers_      = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
                                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");
        k_df_taps_gather_   = l0_.get_kernel(mod_q4df_,     "q4df_taps_gather_bf16");
        k_df_i8_m8_nosplit_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
        k_df_i8_m8_ks8_     = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
        k_df_i8_m8_ks16_    = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
        k_i8_prefill_       = l0_.get_kernel(mod_i8_tiers_, "qwen4_i8_row_w8a8_prefill");
    }
}

void Qwen3HybridEngine::load_config_and_weights(const std::string& model_dir,
                                               const std::string& kernel_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "qwen3_5";
    cfg_.hidden_size         = (int)tc.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)tc.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)tc.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim            = (int)tc.at("head_dim").as_int();
    cfg_.vocab_size          = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)tc.at("rms_norm_eps").as_double(1e-6);
    cfg_.tie_word_embeddings = tc.has("tie_word_embeddings") ? tc.at("tie_word_embeddings").as_bool() : false;
    cfg_.attn_output_gate    = tc.has("attn_output_gate") ? tc.at("attn_output_gate").as_bool() : true;

    double prf = tc.has("partial_rotary_factor") ? tc.at("partial_rotary_factor").as_double(0.25) : 0.25;
    if (tc.has("rope_parameters")) {
        const auto& rp = tc.at("rope_parameters");
        if (rp.has("rope_theta")) cfg_.rope_theta = rp.at("rope_theta").as_double(10000000.0);
        if (rp.has("partial_rotary_factor")) prf = rp.at("partial_rotary_factor").as_double(prf);
    } else if (tc.has("rope_theta")) {
        cfg_.rope_theta = tc.at("rope_theta").as_double(10000000.0);
    }
    cfg_.rotary_dim = (int)std::llround(cfg_.head_dim * prf);

    cfg_.gdn_num_k_heads = (int)tc.at("linear_num_key_heads").as_int();
    cfg_.gdn_k_head_dim  = (int)tc.at("linear_key_head_dim").as_int();
    cfg_.gdn_num_v_heads = (int)tc.at("linear_num_value_heads").as_int();
    cfg_.gdn_v_head_dim  = (int)tc.at("linear_value_head_dim").as_int();
    cfg_.gdn_conv_kernel = (int)tc.at("linear_conv_kernel_dim").as_int(4);
    cfg_.mtp_num_hidden_layers = tc.has("mtp_num_hidden_layers")
                                 ? (int)tc.at("mtp_num_hidden_layers").as_int(0)
                                 : (root.has("mtp_num_hidden_layers") ? (int)root.at("mtp_num_hidden_layers").as_int(0) : 0);
    cfg_.mtp_pos_shift = tc.has("mtp_pos_shift")
                         ? (int)tc.at("mtp_pos_shift").as_int(0)
                         : (root.has("mtp_pos_shift") ? (int)root.at("mtp_pos_shift").as_int(0) : 0);

    cfg_.is_linear.clear();
    for (const auto& lt : tc.at("layer_types").arr) {
        std::string s = lt.as_str();
        if (s == "linear_attention") cfg_.is_linear.push_back(true);
        else if (s == "full_attention") cfg_.is_linear.push_back(false);
        else throw std::runtime_error("Fail-closed unknown layer_type: " + s);
    }
    if ((int)cfg_.is_linear.size() != cfg_.num_layers) {
        throw std::runtime_error("layer_types length mismatch with num_hidden_layers");
    }

    // Fail-closed compiled-kernel geometry invariants (ADR-006)
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.head_dim != 256 || cfg_.rotary_dim != 64 || !cfg_.attn_output_gate ||
        cfg_.gdn_k_head_dim != 128 || cfg_.gdn_v_head_dim != 128 || cfg_.gdn_conv_kernel != 4 ||
        (cfg_.gdn_num_v_heads % cfg_.gdn_num_k_heads) != 0 ||
        (cfg_.num_heads % cfg_.num_kv_heads) != 0 || (cfg_.num_heads / cfg_.num_kv_heads) > 16) {
        throw std::runtime_error("Unsupported Qwen3Hybrid geometry for compiled kernels (ADR-006)");
    }

    if (const char* shared = std::getenv("XE_Q3_VERIFY_SHARED_KV");
        shared != nullptr && shared[0] == '1' && shared[1] == '\0') {
        if (kv_quant_ != Q3KvQuant::Bf16 || shard_.size != 1) {
            throw std::runtime_error("XE_Q3_VERIFY_SHARED_KV=1 requires BF16 KV on one GPU");
        }
        if (cfg_.num_heads != 24 || cfg_.num_kv_heads != 4 || cfg_.head_dim != 256) {
            throw std::runtime_error("XE_Q3_VERIFY_SHARED_KV=1 requires Q=24, KV=4, head_dim=256");
        }
        try {
            auto module = l0_.load_module(kernel_dir, "qwen3_verify_shared_kv");
            k_attn_verify_shared_kv_ = l0_.get_kernel(module, "q3_attn_verify_shared_kv");
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(
                std::string("XE_Q3_VERIFY_SHARED_KV=1: ") + e.what() +
                "\nBuild the module with ONLY_STEMS=qwen3_verify_shared_kv bash kernels/build_all.sh.");
        }
        std::printf("[qwen3_hybrid] Shared-KV Verify enabled (XE_Q3_VERIFY_SHARED_KV=1)\n");
    }

    global_.H   = cfg_.hidden_size;
    global_.I   = cfg_.intermediate_size;
    global_.Hq  = cfg_.num_heads;
    global_.Hkv = cfg_.num_kv_heads;
    global_.D   = cfg_.head_dim;
    global_.Hk  = cfg_.gdn_num_k_heads;
    global_.Hv  = cfg_.gdn_num_v_heads;
    local_ = q3_local_dims(global_, shard_);
    vocab_ = q3_vocab_rows(cfg_.vocab_size, shard_);
    if (k_lm_head_i8_ && vocab_.count % 16)
        throw std::runtime_error("Qwen3 INT8 head requires vocab_size divisible by 16");
    if (shard_.size > 1 && vocab_.count > 128 * 2048)
        throw std::runtime_error("Qwen3 TP: local vocab exceeds the top-64 scratch capacity");
    c_qkv_ = local_.c_qkv();

    // Fail-closed quantization_config validation (DNR-014 + ADR-006 + ADR-007 XeBit3/XeBit3.6m)
    const Q3QuantHeader qh = q3_validate_quant_config(root);
    const auto& qc = root.at("quantization_config");
    const int default_bits = qh.default_bits;
    const int default_hb = qh.default_had_block;
    const bool require_sign_sha = qh.require_sign_sha;
    xebit_tier_ = qh.xebit_tier;
    cfg_.had_seed = qh.had_seed;

    std::unordered_map<std::string, Q3ModMeta> manifest;
    if (qc.has("quantized_modules") && qc.at("quantized_modules").type == JsonVal::Object) {
        for (const auto& kv : qc.at("quantized_modules").obj) {
            const auto& mv = kv.second;
            Q3ModMeta mm;
            if (mv.has("shape") && mv.at("shape").arr.size() == 2) {
                mm.N = (int)mv.at("shape").arr[0].as_int();
                mm.K = (int)mv.at("shape").arr[1].as_int();
            }
            mm.had_block = mv.has("had_block") ? (int)mv.at("had_block").as_int()
                         : (mv.has("hadamard_block") ? (int)mv.at("hadamard_block").as_int() : default_hb);
            if (mm.had_block != 128 && mm.had_block != 64) {
                throw std::runtime_error("Fail-closed: unsupported per-module had_block=" +
                                         std::to_string(mm.had_block) + " for " + kv.first +
                                         " (require 128 or 64)");
            }
            mm.bits = mv.has("bits") ? (int)mv.at("bits").as_int() : default_bits;
            if (mm.bits != 3 && mm.bits != 4) {
                throw std::runtime_error("Fail-closed: unsupported per-module bits=" +
                                         std::to_string(mm.bits) + " for " + kv.first +
                                         " (require 3 or 4)");
            }
            mm.has_bias_corr = mv.has("bias_corr") ? mv.at("bias_corr").as_bool() : false;
            manifest[strip_model_prefix(kv.first)] = mm;
        }
    }

    // Pre-upload fail-closed VRAM budget check (tier-accurate: XeBit3 ~9.23 GiB, XeBit3.6m ~10.19 GiB, XeBit4 ~12.06 GiB)
    {
        int n_gdn = 0, n_full = 0;
        for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
        double bpw_scale = (default_bits == 3) ? (3.255 / 4.255) : ((default_bits == 0) ? (3.65 / 4.255) : 1.0);
        auto lin_b = [bpw_scale](size_t K, size_t N) -> size_t {
            return (size_t)(((K / 8) * N * 4 + (K / 64) * N * 2 + N * 8) * bpw_scale);
        };
        size_t H = (size_t)local_.H, I = (size_t)local_.I;
        size_t hv_d = (size_t)local_.hv_d();
        size_t gdn_l = lin_b(H, (size_t)local_.c_qkv() + hv_d) + lin_b(H, (size_t)2 * local_.Hv)
                     + lin_b(hv_d, H) + lin_b(H, 2 * I) + lin_b(I, H);
        size_t full_l = lin_b(H, (size_t)local_.qkv_gate_n()) + lin_b((size_t)local_.q_n(), H)
                      + lin_b(H, 2 * I) + lin_b(I, H);
        size_t emb_b = (size_t)cfg_.vocab_size * H * 2;
        if (k_lm_head_i8_) emb_b += (size_t)vocab_.count * (H + sizeof(float));
        else if (!cfg_.tie_word_embeddings) emb_b += (size_t)vocab_.count * H * 2;
        size_t est_w = (size_t)n_gdn * gdn_l + (size_t)n_full * full_l + emb_b;
        size_t est_gdn = (size_t)n_gdn * ((size_t)local_.Hv * 128 * 128 * 4 + 16ULL * c_qkv_ * 2);
        size_t est_kv = (size_t)n_full * q3_kv_layer_bytes(kv_quant_, local_, max_seq_);
        l0_.check_vram_budget(est_w + est_gdn + est_kv + (384ULL << 20), "Qwen3Hybrid-XeBit4 (weights + GDN + KV + scratch)");
    }

    // Generate & upload Hadamard sign vectors (verify SHA-256 when sign_sha256_by_k is present)
    std::set<int> needed_k = {
        cfg_.hidden_size,
        cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim,
        cfg_.num_heads * cfg_.head_dim,
        cfg_.intermediate_size,
    };
    if (qc.has("sign_sha256_by_k")) {
        for (const auto& kv : qc.at("sign_sha256_by_k").obj) {
            size_t parsed = 0;
            int K = std::stoi(kv.first, &parsed);
            if (parsed != kv.first.size() || K <= 0 || K % 64 != 0) {
                throw std::runtime_error("Invalid sign_sha256_by_k key: " + kv.first);
            }
            auto signs = make_hadamard_signs(K, cfg_.had_seed, kv.second.as_str(), true);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            signs_by_k_[K] = d_s;
        }
    }
    for (int K : needed_k) {
        if (signs_by_k_.count(K)) continue;
        if (require_sign_sha) {
            throw std::runtime_error("Fail-closed DNR-014: required sign_sha256_by_k is missing entry for K=" + std::to_string(K));
        }
        if (K % 64 != 0) throw std::runtime_error("K not divisible by 64: " + std::to_string(K));
        auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
        void* d_s = l0_.alloc_device(signs.size(), 64);
        l0_.h2d(d_s, signs.data(), signs.size());
        l0_.sync();
        signs_by_k_[K] = d_s;
    }

    SafetensorsStore st;
    st.open_dir(model_dir);

    std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    SafetensorsStore::H2DStream weight_stream(l0_);
    const std::string emb_key = pfx + ".embed_tokens.weight";
    check_tensor(st.get(emb_key), emb_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
    embed_tokens_ = upload_bf16(l0_, st, emb_key, V * H, &weight_stream);
    const auto head_key = cfg_.tie_word_embeddings ? emb_key : "lm_head.weight";
    const auto& head = st.get(head_key);
    check_tensor(head, head_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
    if (k_lm_head_i8_) {
        const auto* rows = reinterpret_cast<const uint16_t*>(head.data) + (size_t)vocab_.begin * H;
        auto packed = upload_bf16_rows_as_int8_vnni(l0_, rows, vocab_.count, cfg_.hidden_size);
        lm_head_ = packed.q_pack;
        lm_scales_ = packed.d_row;
    } else if (cfg_.tie_word_embeddings) {
        lm_head_ = row_ptr(embed_tokens_, vocab_.begin, cfg_.hidden_size);
    } else if (vocab_.begin == 0 && vocab_.count == cfg_.vocab_size) {
        lm_head_ = upload_bf16(l0_, st, head_key, V * H, &weight_stream);
    } else {
        const auto* rows = reinterpret_cast<const uint16_t*>(head.data) + (size_t)vocab_.begin * H;
        const size_t bytes = (size_t)vocab_.count * H * 2;
        lm_head_ = l0_.alloc_device(bytes, 64);
        l0_.h2d(lm_head_, rows, bytes);
        l0_.sync();
    }
    final_norm_ = upload_bf16(l0_, st, pfx + ".norm.weight", H);

    // Precompute FP32 partial RoPE inv_freq[32] matching vLLM rotary_embedding/base.py
    {
        int half_rot = cfg_.rotary_dim / 2; // 32
        std::vector<float> inv_f(half_rot);
        for (int i = 0; i < half_rot; ++i) {
            inv_f[i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / (float)cfg_.rotary_dim);
        }
        d_inv_freq_ = l0_.alloc_device((size_t)half_rot * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), (size_t)half_rot * sizeof(float));
        l0_.sync();
    }

    const int hv_d = global_.hv_d();
    const int qkv_gate_n = global_.qkv_gate_n();
    const int o_k = global_.q_n();
    const int g_c_qkv = global_.c_qkv();
    // What this rank loads (without --tp these are the whole tensors).
    const auto in_cols = q3_gdn_in_proj_cols(global_, local_, shard_); // q, k, v, z, a, b
    const std::vector<Q3Range> qkvz_cols(in_cols.begin(), in_cols.begin() + 4);
    const std::vector<Q3Range> ab_cols = {{in_cols[4].begin - g_c_qkv - hv_d, in_cols[4].count},
                                          {in_cols[5].begin - g_c_qkv - hv_d, in_cols[5].count}};
    const std::vector<Q3Range> conv_rows(in_cols.begin(), in_cols.begin() + 3);
    const Q3Range gdn_heads{shard_.rank * local_.Hv, local_.Hv};
    const auto qkv_cols = q3_qkv_gate_cols(global_, local_, shard_);
    const auto gu_cols = q3_gate_up_cols(global_, local_, shard_);
    const Q3Range out_k{shard_.rank * local_.hv_d(), local_.hv_d()};
    const Q3Range o_proj_k{shard_.rank * local_.q_n(), local_.q_n()};
    const Q3Range down_k{shard_.rank * local_.I, local_.I};
    auto signs_at = [&](int full_K, int k0) {
        return static_cast<void*>(static_cast<int8_t*>(signs_by_k_.at(full_K)) + k0);
    };

    StagingBuf stage(l0_, 128ULL * 1024 * 1024, weight_stream);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_linear = cfg_.is_linear[l];
        std::string lp = pfx + ".layers." + std::to_string(l);
        lw.input_layernorm          = upload_bf16(l0_, st, lp + ".input_layernorm.weight", H);
        lw.post_attention_layernorm = upload_bf16(l0_, st, lp + ".post_attention_layernorm.weight", H);

        if (lw.is_linear) {
            {
                int64_t r_qkv = st.get(lp + ".linear_attn.in_proj_qkv.q_pack").shape[0];
                int64_t r_z   = st.get(lp + ".linear_attn.in_proj_z.q_pack").shape[0];
                int64_t r_a   = st.get(lp + ".linear_attn.in_proj_a.q_pack").shape[0];
                int64_t r_b   = st.get(lp + ".linear_attn.in_proj_b.q_pack").shape[0];
                if (r_qkv == r_z && r_qkv == r_a && r_qkv == r_b) {
                    lw.in_proj_qkvz = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z",
                         lp + ".linear_attn.in_proj_a",   lp + ".linear_attn.in_proj_b"},
                        default_hb, cfg_.hidden_size, global_.in_proj_n(), default_bits, manifest, in_cols);
                    lw.ab_fused = true;
                } else {
                    lw.in_proj_qkvz = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z"},
                        default_hb, cfg_.hidden_size, g_c_qkv + hv_d, default_bits, manifest, qkvz_cols);
                    lw.in_proj_ab = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_a", lp + ".linear_attn.in_proj_b"},
                        default_hb, cfg_.hidden_size, 2 * cfg_.gdn_num_v_heads, default_bits, manifest, ab_cols);
                    lw.ab_fused = false;
                }
            }
            lw.gdn_out_proj = load_fused_linear(l0_, st, stage,
                {lp + ".linear_attn.out_proj"}, default_hb, hv_d, cfg_.hidden_size, default_bits, manifest, {}, out_k);
            lw.gdn_out_proj.signs = signs_at(hv_d, out_k.begin);
            {
                const auto& tc = st.get(lp + ".linear_attn.conv1d.weight");
                if (tc.shape.size() != 3 || tc.shape[0] != g_c_qkv || tc.shape[1] != 1 || tc.shape[2] != 4)
                    throw std::runtime_error("Unexpected conv1d.weight shape on " + lp);
                const auto& ta = st.get(lp + ".linear_attn.A_log");
                if (ta.shape.size() != 1 || ta.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected A_log shape on " + lp);
                const auto& td = st.get(lp + ".linear_attn.dt_bias");
                if (td.shape.size() != 1 || td.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected dt_bias shape on " + lp);
                const auto& tn = st.get(lp + ".linear_attn.norm.weight");
                if (tn.shape.size() != 1 || tn.shape[0] != cfg_.gdn_v_head_dim)
                    throw std::runtime_error("Unexpected linear_attn.norm.weight shape on " + lp);
            }
            lw.conv1d_w   = upload_bf16_rows(l0_, st, lp + ".linear_attn.conv1d.weight", (size_t)g_c_qkv, 4, conv_rows);
            lw.A_log      = upload_f32_range(l0_, st, lp + ".linear_attn.A_log", (size_t)cfg_.gdn_num_v_heads, gdn_heads);
            lw.dt_bias    = upload_f32_range(l0_, st, lp + ".linear_attn.dt_bias", (size_t)cfg_.gdn_num_v_heads, gdn_heads);
            lw.gdn_norm_w = upload_as_bf16(l0_, st, lp + ".linear_attn.norm.weight", (size_t)cfg_.gdn_v_head_dim);
        } else {
            lw.q_norm = upload_bf16(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
            lw.k_norm = upload_bf16(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            lw.qkv_gate_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
                default_hb, cfg_.hidden_size, qkv_gate_n, default_bits, manifest, qkv_cols);
            lw.attn_o_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.o_proj"}, default_hb, o_k, cfg_.hidden_size, default_bits, manifest, {}, o_proj_k);
            lw.attn_o_proj.signs = signs_at(o_k, o_proj_k.begin);
        }

        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, default_hb, cfg_.hidden_size, 2 * cfg_.intermediate_size, default_bits, manifest, gu_cols);
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, default_hb, cfg_.intermediate_size, cfg_.hidden_size, default_bits, manifest, {}, down_k);
        lw.mlp_down.signs = signs_at(cfg_.intermediate_size, down_k.begin);
        for (Q3PackedLinear* lin : {&lw.in_proj_qkvz, &lw.in_proj_ab, &lw.qkv_gate_proj, &lw.mlp_gate_up}) {
            if (lin->q_pack != nullptr) lin->signs = signs_at(cfg_.hidden_size, 0);
        }
    }
    l0_.sync();

    const char* nm_env = std::getenv("XE_NO_MTP");
    const bool no_mtp = (nm_env != nullptr && nm_env[0] != '\0' && std::strcmp(nm_env, "0") != 0);
    const bool has_embedded_mtp = st.has("mtp.pre_fc_norm_embedding.weight") ||
                                  st.has("model.mtp.pre_fc_norm_embedding.weight");
    if (shard_.rank == 0 && !no_mtp && (!mtp_weights_path_.empty() || has_embedded_mtp)) {
        SafetensorsStore mtp_st_owned;
        if (!mtp_weights_path_.empty()) {
            std::filesystem::path mp(mtp_weights_path_);
            if (!std::filesystem::exists(mp)) {
                throw std::runtime_error("Fail-closed: --mtp-weights path does not exist: " + mtp_weights_path_);
            }
            if (std::filesystem::is_directory(mp)) {
                std::string cfg_path = (mp / "config.json").string();
                std::ifstream mifs(cfg_path);
                if (mifs) {
                    std::string mtxt((std::istreambuf_iterator<char>(mifs)), std::istreambuf_iterator<char>());
                    JsonVal mroot = JsonParser::parse(mtxt);
                    const JsonVal& mtc = mroot.has("text_config") ? mroot.at("text_config") : mroot;
                    int mh  = mtc.has("hidden_size") ? (int)mtc.at("hidden_size").as_int() : global_.H;
                    int mi  = mtc.has("intermediate_size") ? (int)mtc.at("intermediate_size").as_int() : global_.I;
                    int mhq = mtc.has("num_attention_heads") ? (int)mtc.at("num_attention_heads").as_int() : global_.Hq;
                    int mhkv = mtc.has("num_key_value_heads") ? (int)mtc.at("num_key_value_heads").as_int() : global_.Hkv;
                    int md  = mtc.has("head_dim") ? (int)mtc.at("head_dim").as_int() : global_.D;
                    int ml  = mtc.has("mtp_num_hidden_layers") ? (int)mtc.at("mtp_num_hidden_layers").as_int(1) : 1;
                    if (!q3_validate_mtp_geometry(global_, mh, mi, mhq, mhkv, md, ml)) {
                        throw std::runtime_error("Fail-closed: MTP checkpoint geometry mismatch in " + mtp_weights_path_);
                    }
                    if (mtc.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mtc.at("mtp_pos_shift").as_int(0);
                    else if (mroot.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mroot.at("mtp_pos_shift").as_int(0);
                }
                mtp_st_owned.open_dir(mtp_weights_path_);
            } else {
                mtp_st_owned.open_file(mtp_weights_path_);
            }
        }
        const SafetensorsStore& mst = mtp_weights_path_.empty() ? st : mtp_st_owned;
        std::string mpfx = mst.has("mtp.pre_fc_norm_embedding.weight") ? "mtp"
                         : (mst.has("model.mtp.pre_fc_norm_embedding.weight") ? "model.mtp" : "");
        if (mpfx.empty()) {
            throw std::runtime_error("Fail-closed: no mtp.pre_fc_norm_embedding.weight found in " +
                                     (mtp_weights_path_.empty() ? model_dir_ : mtp_weights_path_));
        }

        const int g_H = global_.H, g_I = global_.I, g_Hq = global_.Hq, g_Hkv = global_.Hkv, g_D = global_.D;
        const int g_qkv_n = global_.qkv_gate_n();
        const int g_o_k = global_.q_n();
        if ((g_H % 128) != 0 || ((2 * g_H) % 128) != 0 || (g_o_k % 128) != 0 ||
            (g_I % 128) != 0 || (g_qkv_n % 16) != 0) {
            throw std::runtime_error("Fail-closed: Qwen3 MTP dims must align to 128 (K) and 16 (N)");
        }

        d_mtp_pre_fc_norm_emb_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_embedding.weight", (size_t)g_H);
        d_mtp_pre_fc_norm_hid_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_hidden.weight", (size_t)g_H);
        d_mtp_norm_w_          = upload_as_bf16(l0_, mst, mpfx + ".norm.weight", (size_t)g_H);

        const std::string mlp0 = mpfx + ".layers.0";
        mtp_layer_.is_linear = false;
        mtp_layer_.input_layernorm          = upload_as_bf16(l0_, mst, mlp0 + ".input_layernorm.weight", (size_t)g_H);
        mtp_layer_.post_attention_layernorm = upload_as_bf16(l0_, mst, mlp0 + ".post_attention_layernorm.weight", (size_t)g_H);
        mtp_layer_.q_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.q_norm.weight", (size_t)g_D);
        mtp_layer_.k_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.k_norm.weight", (size_t)g_D);

        auto get_or_make_signs = [&](int K) -> void* {
            auto it = signs_by_k_.find(K);
            if (it != signs_by_k_.end()) return it->second;
            auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            signs_by_k_[K] = d_s;
            return d_s;
        };

        const bool fc_xebit = mst.has(mpfx + ".fc.q_pack");
        if (fc_xebit) {
            mtp_fc_w_ = load_fused_linear(l0_, mst, stage, {mpfx + ".fc"}, default_hb, 2 * g_H, g_H,
                                          default_bits, manifest);
            mtp_fc_w_.signs = get_or_make_signs(2 * g_H);
        } else {
            auto fc_rows = read_tv_bf16_2d(mst, mpfx + ".fc.weight", g_H, 2 * g_H);
            mtp_fc_w_ = upload_q3_i8_vnni(l0_, fc_rows.data(), g_H, 2 * g_H);
        }

        const bool layer_xebit = mst.has(mlp0 + ".self_attn.q_proj.q_pack");
        if (layer_xebit) {
            mtp_layer_.qkv_gate_proj = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".self_attn.q_proj", mlp0 + ".self_attn.k_proj", mlp0 + ".self_attn.v_proj"},
                default_hb, g_H, g_qkv_n, default_bits, manifest);
            mtp_layer_.qkv_gate_proj.signs = get_or_make_signs(g_H);
            mtp_layer_.attn_o_proj = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".self_attn.o_proj"}, default_hb, g_o_k, g_H, default_bits, manifest);
            mtp_layer_.attn_o_proj.signs = get_or_make_signs(g_o_k);
            mtp_layer_.mlp_gate_up = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".mlp.gate_proj", mlp0 + ".mlp.up_proj"}, default_hb, g_H, 2 * g_I, default_bits, manifest);
            mtp_layer_.mlp_gate_up.signs = get_or_make_signs(g_H);
            mtp_layer_.mlp_down = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".mlp.down_proj"}, default_hb, g_I, g_H, default_bits, manifest);
            mtp_layer_.mlp_down.signs = get_or_make_signs(g_I);
        } else {
            auto qw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.q_proj.weight", (int64_t)g_Hq * 2 * g_D, g_H);
            auto kw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.k_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            auto vw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.v_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            std::vector<uint16_t> qkv_w;
            qkv_w.reserve(qw.size() + kw.size() + vw.size());
            qkv_w.insert(qkv_w.end(), qw.begin(), qw.end());
            qkv_w.insert(qkv_w.end(), kw.begin(), kw.end());
            qkv_w.insert(qkv_w.end(), vw.begin(), vw.end());
            mtp_layer_.qkv_gate_proj = upload_q3_i8_vnni(l0_, qkv_w.data(), g_qkv_n, g_H);

            auto ow = read_tv_bf16_2d(mst, mlp0 + ".self_attn.o_proj.weight", g_H, g_o_k);
            mtp_layer_.attn_o_proj = upload_q3_i8_vnni(l0_, ow.data(), g_H, g_o_k);

            auto gw = read_tv_bf16_2d(mst, mlp0 + ".mlp.gate_proj.weight", g_I, g_H);
            auto uw = read_tv_bf16_2d(mst, mlp0 + ".mlp.up_proj.weight", g_I, g_H);
            std::vector<uint16_t> gu_w;
            gu_w.reserve(gw.size() + uw.size());
            gu_w.insert(gu_w.end(), gw.begin(), gw.end());
            gu_w.insert(gu_w.end(), uw.begin(), uw.end());
            mtp_layer_.mlp_gate_up = upload_q3_i8_vnni(l0_, gu_w.data(), 2 * g_I, g_H);

            auto dw = read_tv_bf16_2d(mst, mlp0 + ".mlp.down_proj.weight", g_H, g_I);
            mtp_layer_.mlp_down = upload_q3_i8_vnni(l0_, dw.data(), g_H, g_I);
        }
        cfg_.has_mtp = true;
        cfg_.mtp_num_hidden_layers = std::max(1, cfg_.mtp_num_hidden_layers);
        if (!mtp_weights_path_.empty()) mtp_st_owned.close_all();
        std::printf("[qwen3_mtp] Loaded native MTP layer (fc=%s, layer=%s, pos_shift=%d, src=%s)\n",
                    fc_xebit ? "XeBit" : "INT8_VNNI", layer_xebit ? "XeBit" : "INT8_VNNI",
                    cfg_.mtp_pos_shift, mtp_weights_path_.empty() ? "model" : mtp_weights_path_.c_str());
    }
    st.close_all();
}

void Qwen3HybridEngine::alloc_scratch_and_kv(int prefill_chunk, uint64_t auto_vram_bytes) {
    const Q3Dims& d = local_;
    const bool rank0_mtp = (cfg_.has_mtp && shard_.rank == 0);
    const Q3Dims& sd = rank0_mtp ? global_ : local_;
    const Q3KvRowBytes kv_row = q3_kv_row_bytes(kv_quant_, d.D);
    const size_t kv_data = q3_kv_rows(max_seq_) * d.Hkv * kv_row.data;
    const size_t kv_scale = q3_kv_rows(max_seq_) * d.Hkv * kv_row.scale;
    const size_t kv_per_mtp = q3_kv_rows(max_seq_) * global_.Hkv * global_.D * sizeof(uint16_t);
    size_t s_per_gdn   = (size_t)d.Hv * 128 * 128 * sizeof(float);
    size_t ring_per_gdn = 16ULL * c_qkv_ * sizeof(uint16_t);
    size_t save_per_gdn = (size_t)kQ3MaxVerifyRows * (c_qkv_ + 2 * d.Hv) * sizeof(uint16_t);

    size_t state_bytes = 0;
    for (const auto& lw : layers_) {
        if (lw.is_linear) state_bytes += s_per_gdn + ring_per_gdn + save_per_gdn;
        else state_bytes += q3_kv_layer_bytes(kv_quant_, d, max_seq_);
    }
    if (rank0_mtp) state_bytes += 2ULL * kv_per_mtp;
    // Logits, chunked-GDN sub-range buffers and small fixed scratch.
    size_t fixed_bytes = (size_t)kQ3MaxVerifyRows * vocab_.count * sizeof(float) + (256ULL << 20);

    const Q3ScratchPerRow per_local = q3_scratch_per_row(d);
    const Q3ScratchPerRow per_sd    = q3_scratch_per_row(sd);
    Q3ScratchPerRow per = per_local;
    if (rank0_mtp) {
        per.proj     = std::max(per_local.proj,     per_sd.proj);
        per.q        = std::max(per_local.q,        per_sd.q);
        per.gate     = std::max(per_local.gate,     per_sd.gate);
        per.attn_out = std::max(per_local.attn_out, per_sd.attn_out);
        per.o_out    = std::max(per_local.o_out,    per_sd.o_out);
        per.mlp_act  = std::max(per_local.mlp_act,  per_sd.mlp_act);
        per.mlp_out  = std::max(per_local.mlp_out,  per_sd.mlp_out);
        per.xi8      = std::max({per_local.xi8, per_sd.xi8, (size_t)2 * global_.H});
    }
    size_t mtp_per_row = rank0_mtp ? ((size_t)global_.H * 2 * 6) : 0; // d_mtp_in_h_ + d_mtp_norm_pair_(2) + d_mtp_concat_(2) + d_mtp_embed_tmp_
    uint64_t vram = l0_.total_vram_bytes_;
    if (auto_vram_bytes != 0 && vram != 0) vram = std::min(vram, auto_vram_bytes);
    uint64_t free_bytes = 0;
    if (vram != 0) {
        // Configurable driver reserve (as in check_vram_budget) plus 1.5 GiB for a drafter loaded after the target.
        const uint64_t used = l0_.alloc_device_bytes_ + state_bytes + fixed_bytes + vram_reserve_bytes() + (1536ULL << 20);
        free_bytes = vram > used ? vram - used : 1;
    }
    max_batch_ = q3_pick_prefill_chunk(prefill_chunk, per.total() + mtp_per_row, free_bytes);
    max_decode_batch_ = std::min(kQ3MaxVerifyRows, max_batch_);
    const char* sub_env = std::getenv("XE_WY_SUB");
    wy_sub_ = env_flag_on("XE_NO_WY_GDN") ? 0 : q3_wy_sub_rows(max_batch_, sub_env ? std::atoi(sub_env) : 0);

    l0_.check_vram_budget(state_bytes + fixed_bytes + (per.total() + mtp_per_row) * (size_t)max_batch_,
                          "Qwen3Hybrid-XeBit4 (GDN + KV + scratch)");

    for (auto& lw : layers_) {
        if (lw.is_linear) {
            lw.S_state      = l0_.alloc_device(s_per_gdn, 64);
            lw.conv_ring    = l0_.alloc_device(ring_per_gdn, 64);
            lw.raw_qkv_save = l0_.alloc_device((size_t)max_decode_batch_ * c_qkv_ * 2, 64);
            lw.ab_save      = l0_.alloc_device((size_t)max_decode_batch_ * 2 * d.Hv * 2, 64);
        } else {
            lw.k_cache = l0_.alloc_device(kv_data, 64);
            lw.v_cache = l0_.alloc_device(kv_data, 64);
            if (kv_scale != 0) {
                lw.k_scale = l0_.alloc_device(kv_scale, 64);
                lw.v_scale = l0_.alloc_device(kv_scale, 64);
            }
        }
    }
    if (rank0_mtp) {
        mtp_layer_.k_cache = l0_.alloc_device(kv_per_mtp, 64);
        mtp_layer_.v_cache = l0_.alloc_device(kv_per_mtp, 64);
    }

    const size_t M = (size_t)max_batch_;
    const size_t gdn_rows = (size_t)(wy_sub_ > 0 ? wy_sub_ : max_batch_);
    const size_t xi8_rows = std::max<size_t>(M, 2 * (size_t)max_decode_batch_); // the digit split quantizes 2*M rows

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * per.hidden, 64);
    d_norm_      = shard_.size > 1 ? l0_.alloc_device_peer(M * per.norm, 64) : l0_.alloc_device(M * per.norm, 64);
    d_qkvz_      = l0_.alloc_device(M * per.proj, 64);
    d_qkv_gate_  = d_qkvz_;
    d_mlp_gu_    = d_qkvz_;
    d_ab_        = l0_.alloc_device(M * per.ab, 64);
    d_qkv_conv_  = l0_.alloc_device(gdn_rows * c_qkv_ * 2, 64);
    d_gdn_o_     = l0_.alloc_device(gdn_rows * d.hv_d() * 2, 64);
    d_q_         = l0_.alloc_device(M * per.q, 64);
    d_gate_      = l0_.alloc_device(M * per.gate, 64);
    d_attn_out_  = l0_.alloc_device(M * per.attn_out, 64);
    d_gdn_y_     = d_attn_out_;
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * std::max(d.Hq, sd.Hq) * max_splits_ * d.D * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * std::max(d.Hq, sd.Hq) * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * per.o_out, 64);
    d_mlp_act_   = l0_.alloc_device(M * per.mlp_act, 64);
    d_mlp_out_   = l0_.alloc_device(M * per.mlp_out, 64);

    if (rank0_mtp) {
        d_mtp_in_h_      = l0_.alloc_device(M * global_.H * 2, 64);
        d_mtp_norm_pair_ = l0_.alloc_device(2 * M * global_.H * 2, 64);
        d_mtp_concat_    = l0_.alloc_device(M * 2 * global_.H * 2, 64);
        d_mtp_embed_tmp_ = l0_.alloc_device(M * global_.H * 2, 64);
        h_mtp_tok_       = static_cast<int*>(l0_.alloc_host(64, 64));
        h_mtp_pos_       = static_cast<int*>(l0_.alloc_host(64, 64));
        h_mtp_out_       = static_cast<int*>(l0_.alloc_host(64, 64));
    }

    if (wy_sub_ > 0) {
        const size_t sub = (size_t)wy_sub_, n_chunks = (sub + 63) / 64;
        const size_t chunk_mat = (size_t)d.Hv * n_chunks * 64 * 128 * 2;
        d_wy_qn_   = l0_.alloc_device(sub * d.Hk * 128 * sizeof(float), 64);
        d_wy_kn_   = l0_.alloc_device(sub * d.Hk * 128 * sizeof(float), 64);
        d_wy_dec_  = l0_.alloc_device(sub * d.Hv * sizeof(float), 64);
        d_wy_bet_  = l0_.alloc_device(sub * d.Hv * sizeof(float), 64);
        d_wy_w_    = l0_.alloc_device(chunk_mat, 64);
        d_wy_u_    = l0_.alloc_device(chunk_mat, 64);
        d_wy_kd_   = l0_.alloc_device(chunk_mat, 64);
        d_wy_qd_   = l0_.alloc_device(chunk_mat, 64);
        d_wy_qk_   = l0_.alloc_device((size_t)d.Hv * n_chunks * 64 * 64 * 2, 64);
        d_wy_gend_ = l0_.alloc_device((size_t)d.Hv * n_chunks * sizeof(float), 64);
    }

    int lm_tile = k_lm_head_i8_ ? 128 : 1024;
    num_lm_wg_      = (vocab_.count + lm_tile - 1) / lm_tile;
    const int wg_cap = std::max(num_lm_wg_, (shard_.rank == 0) ? ((cfg_.vocab_size + 127) / 128) : num_lm_wg_);
    d_wg_max_val_   = l0_.alloc_device((size_t)max_decode_batch_ * wg_cap * sizeof(float), 64);
    d_wg_max_idx_   = l0_.alloc_device((size_t)max_decode_batch_ * wg_cap * sizeof(int), 64);
    d_out_tok_      = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
    const size_t logits_floats = std::max<size_t>((size_t)max_decode_batch_ * vocab_.count,
                                                  (shard_.rank == 0) ? (size_t)cfg_.vocab_size : 0ULL);
    d_logits_       = l0_.alloc_device(logits_floats * sizeof(float), 64);
    d_topk_part_val_= l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_= l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_     = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(float), 64);
    d_topk_idx_     = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(int), 64);

    d_xi8_        = l0_.alloc_device(xi8_rows * per.xi8, 64);
    d_sx_         = l0_.alloc_device(xi8_rows * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host(M * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(kQ3MaxVerifyRows * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(kQ3MaxVerifyRows * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(kQ3MaxVerifyRows * sizeof(int), 64));

    if (shard_.size > 1) {
        h_top64_val_ = static_cast<float*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(float), 64));
        h_top64_idx_ = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(int), 64));
        tp_.slot_stride = max_batch_ * d.H;
        tp_.d_recv       = l0_.alloc_device_peer((size_t)2 * shard_.size * tp_.slot_stride * 2, 64);
        tp_.d_flags      = l0_.alloc_device_peer((size_t)shard_.size * sizeof(uint32_t), 64);
        tp_.d_epoch      = l0_.alloc_device(65 * 64, 64);
        tp_.d_peer_bufs  = l0_.alloc_device((size_t)shard_.size * sizeof(uint64_t), 64);
        tp_.d_peer_flags = l0_.alloc_device((size_t)shard_.size * sizeof(uint64_t), 64);
        tp_.h_err        = static_cast<int*>(l0_.alloc_host(64, 64));
        tp_.h_err[0] = 0;
        l0_.memset_zero(tp_.d_flags, (size_t)shard_.size * sizeof(uint32_t));
        l0_.memset_zero(tp_.d_epoch, 65 * 64);
        l0_.sync();
    }
}

void Qwen3HybridEngine::reset_state() {
    if (commit_seq_ != 0) {
        l0_.wait_submission(commit_seq_);
        commit_seq_ = 0;
    }
    size_t s_bytes = (size_t)local_.Hv * 128 * 128 * sizeof(float);
    size_t r_bytes = 16ULL * c_qkv_ * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (lw.is_linear) {
            l0_.memset_zero(lw.S_state, s_bytes);
            l0_.memset_zero(lw.conv_ring, r_bytes);
        }
    }
    if (cfg_.has_mtp && shard_.rank == 0) {
        l0_.memset_zero(d_mtp_in_h_, (size_t)max_batch_ * global_.H * 2);
        if (mtp_layer_.k_cache) {
            const size_t kv_rows = ((size_t)max_seq_ + 63) & ~(size_t)63;
            const size_t kv_b = kv_rows * global_.Hkv * global_.D * sizeof(uint16_t);
            l0_.memset_zero(mtp_layer_.k_cache, kv_b);
            l0_.memset_zero(mtp_layer_.v_cache, kv_b);
        }
    }
    l0_.sync();
    imm_dirty_ = false;
    for (Qwen3HybridEngine* peer : peers_) peer->reset_state();
}

void Qwen3HybridEngine::launch_dense_linear_prequant(const Q3PackedLinear& lin, void* out, int M, int row_off) {
    static const bool disable_m256 = env_flag_on("XE_NO_M256_DPAS");
    void* xi8_ptr = static_cast<uint8_t*>(d_xi8_) + (size_t)row_off * (size_t)lin.K;
    void* sx_ptr  = static_cast<float*>(d_sx_) + (size_t)row_off;
    if (lin.bits == 3) {
        if (!disable_m256 && M > 64 && lin.N >= 256) {
            const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
            const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
            const uint32_t lx = use_l512 ? 512u : 256u;
            const int m_tile = use_l512 ? 256 : 128;
            const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
            l0_.launch(k_x3_dpas_m256_, gx, gy, 1, lx, 1, 1,
                       xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                       out, M, lin.N, lin.K);
            return;
        }
        ze_kernel_handle_t k_dpas;
        int sg_m, wg_n;
        bool small_sk4 = (M <= 32);
        if (M <= 16)            { k_dpas = k_x3_dpas_m16_128_;  sg_m = 16;  wg_n = 2;  }
        else if (M <= 32)       { k_dpas = k_x3_dpas_m32_;      sg_m = 32;  wg_n = 2;  }
        else if (M <= 64)       { k_dpas = k_x3_dpas_m64_;      sg_m = 64;  wg_n = 16; }
        else if (lin.N <= 5120) { k_dpas = k_x3_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
        else                    { k_dpas = k_x3_dpas_m128_;     sg_m = 128; wg_n = 16; }
        uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
        uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
        uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
        int dump = 0;
        l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
                   xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                   out, d_ci32_dummy_, M, lin.N, lin.K, dump);
        return;
    }
    if (!disable_m256 && M > 64 && lin.N >= 256) {
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
        const uint32_t lx = use_l512 ? 512u : 256u;
        const int m_tile = use_l512 ? 256 : 128;
        const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_dpas_m256_, gx, gy, 1, lx, 1, 1,
                   xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                   out, M, lin.N, lin.K);
        return;
    }
    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)            { k_dpas = k_dpas_m16_sk4_128_; sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)       { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)       { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
    else                    { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }
    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

// One projection. q3_plan_linear picks the path; a verify batch of any M up to 16 is one activation-quantize launch
// plus one XMX launch that reads the weights once.
void Qwen3HybridEngine::launch_dense_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    void* signs = lin.signs;
    const bool b3 = lin.bits == 3;
    const bool had64 = lin.had_block == 64;
    const Q3LinearPlan plan = q3_plan_linear(M, lin.bits, lin.K, max_decode_batch_, verify_w4a8_, use_dpas_m1_);

    if (plan.kind == Q3Gemm::SimtPerRow) {
        const uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        const int step = b3 ? 1 : 8; // the XeBit3 SIMT kernels take one row, the XeBit4 ones up to eight
        for (int off = 0; off < M; off += step) {
            const int mc = std::min(step, M - off);
            ze_kernel_handle_t k = b3 ? (had64 ? k_x3_dec64_m1_ : k_x3_dec128_m1_)
                                      : (had64 ? k_dec64_[mc] : k_dec128_[mc]);
            void* x_ptr = (uint8_t*)x + (size_t)off * lin.K * 2;
            void* o_ptr = (uint8_t*)out + (size_t)off * lin.N * 2;
            l0_.launch(k, gx, 1, 1, 128, 1, 1,
                       x_ptr, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, o_ptr, lin.N, lin.K);
        }
        return;
    }

    const bool a16 = plan.kind == Q3Gemm::DpasA16;
    ze_kernel_handle_t k_act = a16 ? (had64 ? k_fwht64_actq16_ : k_fwht128_actq16_)
                                   : (had64 ? k_fwht64_actq_ : k_fwht128_actq_);
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
    if (!a16 && M > max_decode_batch_) {
        launch_dense_linear_prequant(lin, out, M);
        return;
    }
    // Decode and verify run the 128-GRF split-K kernels, prefill the 256-GRF ones.
    ze_kernel_handle_t k_dpas;
    int wg_n = 2; // 16-column sub-tiles of N per work-group
    if (M <= max_decode_batch_) {
        const bool sk8 = use_sk8_wgn1_ && q3_use_sk8_wgn1(lin.N, lin.K, lin.bits);
        wg_n = sk8 ? 1 : 2;
        if (plan.tile_rows == 8) {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m8_sk8_128_ : k_dpas_m8_sk8_128_)
                         : (b3 ? k_x3_dpas_m8_128_     : k_dpas_m8_sk4_128_);
        } else if (plan.tile_rows == 16) {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m16_sk8_128_ : k_dpas_m16_sk8_128_)
                         : (b3 ? k_x3_dpas_m16_128_     : k_dpas_m16_sk4_128_);
        } else {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m32_sk8_128_ : k_dpas_m32_sk8_128_)
                         : (b3 ? k_x3_dpas_m32_128_     : k_dpas_m32_sk4_128_);
        }
    } else if (plan.tile_rows == 32) {
        k_dpas = b3 ? k_x3_dpas_m32_ : k_dpas_m32_sk4_;
    } else if (plan.tile_rows == 64) {
        k_dpas = b3 ? k_x3_dpas_m64_ : k_dpas_m64_;
        wg_n = 16;
    } else if (lin.N <= 5120) {
        k_dpas = b3 ? k_x3_dpas_m128_wg8_ : k_dpas_m128_wg8_;
        wg_n = 8;
    } else {
        k_dpas = b3 ? k_x3_dpas_m128_ : k_dpas_m128_;
        wg_n = 16;
    }
    const uint32_t lx = (wg_n <= 2) ? 128u : (uint32_t)(wg_n * 16); // split-K tiles: 4x2 or 8x1 = 8 subgroups = 128 threads
    const uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    const uint32_t gy = (uint32_t)((plan.rows + plan.tile_rows - 1) / plan.tile_rows);
    const int dump = a16 ? 2 : 0; // 2: the kernel recombines the two digit rows of each token
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, plan.rows, lin.N, lin.K, dump);
}

// Chunked (WY) GDN prefill: conv -> q/k norm + gates -> 64-token WY chunks -> output norm and gate, one sub-range of
// wy_sub_ rows at a time so the intermediates stay in cache. Replaces the serial per-token recurrence.
void Qwen3HybridEngine::enqueue_gdn_chunked(const Q3LayerWeights& lw, int M, void* ab_ptr, int ab_stride,
                                            int qkvz_stride, bool fuse_out_actq) {
    const int Hk = local_.Hk, Hv = local_.Hv, hv_d = local_.hv_d();
    const int commit_state = 1, write_out = 1;
    for (int t0 = 0; t0 < M; t0 += wy_sub_) {
        const int ms = std::min(wy_sub_, M - t0);
        const int n_chunks = (ms + 63) / 64;
        l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv_ + 2047) / 2048), (uint32_t)((ms + 15) / 16), 1, 256, 1, 1,
                   d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_positions_, ms, c_qkv_, qkvz_stride, t0);
        l0_.launch(k_gdn_prep_qkab_, (uint32_t)((ms + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                   d_qkv_conv_, static_cast<uint16_t*>(ab_ptr) + (size_t)t0 * ab_stride, lw.A_log, lw.dt_bias,
                   d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_, ms, Hk, Hv, ab_stride);
        l0_.launch(k_gdn_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                   d_qkv_conv_, d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_, ms, Hk, Hv, n_chunks);
        l0_.launch(k_gdn_wy_recur_, 4u, (uint32_t)Hv, 1, 128, 1, 1,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                   lw.S_state, d_gdn_o_, ms, Hv, n_chunks, commit_state, write_out);
        if (fuse_out_actq) {
            l0_.launch(k_gdn_norm_gate_fwht_, (uint32_t)ms, 1, 1, 256, 1, 1,
                       d_gdn_o_, static_cast<uint16_t*>(d_qkvz_) + (size_t)t0 * qkvz_stride, lw.gdn_norm_w,
                       lw.gdn_out_proj.signs, static_cast<int8_t*>(d_xi8_) + (size_t)t0 * hv_d,
                       static_cast<float*>(d_sx_) + t0, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)ms, 1, 16, 1, 1,
                       d_gdn_o_, static_cast<uint16_t*>(d_qkvz_) + (size_t)t0 * qkvz_stride, lw.gdn_norm_w,
                       static_cast<uint16_t*>(d_gdn_y_) + (size_t)t0 * hv_d, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
        }
    }
    l0_.launch(k_gdn_conv_ring_, (uint32_t)((c_qkv_ + 255) / 256), 3u, 1, 256, 1, 1,
               d_qkvz_, lw.conv_ring, d_positions_, M, c_qkv_, qkvz_stride);
}

// Sums the BF16 [M, H] partial outputs of all ranks in place.
void Qwen3HybridEngine::enqueue_allreduce(void* buf, int M) {
    if (shard_.size <= 1) return;
    const int H = cfg_.hidden_size;
    const int rank = shard_.rank, size = shard_.size;
    const int n_elems = M * H;
    const int stripes = M <= max_decode_batch_ ? q3_ar_stripes(H, M) : 1;
    if (!tp_.p2p) {
        if (M <= max_decode_batch_) {
            l0_.launch(k_tp_ar_host_small_, (uint32_t)(M * stripes), 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.h_recv, tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, size, H / stripes, tp_.slot_stride);
        } else {
            tp_.large_slot ^= 1;
            const int slot = tp_.large_slot;
            const size_t dst_off_bytes = ((size_t)(slot * size + rank)) * (size_t)tp_.slot_stride * 2u;
            const size_t copy_bytes = (size_t)n_elems * 2u;
            void* pdst = static_cast<uint8_t*>(tp_.h_recv) + dst_off_bytes;
            l0_.d2h(pdst, buf, copy_bytes);
            l0_.launch(k_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, size);
            const uint32_t n_vec = (uint32_t)(n_elems >> 3);
            const uint32_t gx = (n_vec + 255u) / 256u;
            l0_.launch(k_tp_ar_host_pipe_, gx, 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.h_recv, tp_.d_epoch, slot, rank, size, n_elems, tp_.slot_stride);
        }
        return;
    }
    if (M <= max_decode_batch_) {
        if (k_tp_ar_rows_) {
            l0_.launch(k_tp_ar_rows_, (uint32_t)(M * stripes), 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.d_peer_bufs, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err,
                       rank, size, H / stripes, tp_.slot_stride, 1);
            return;
        }
        l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                   buf, tp_.d_peer_bufs, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size, n_elems, tp_.slot_stride);
        return;
    }
    tp_.large_slot ^= 1;
    const int slot = tp_.large_slot;
    static const bool force_d2d = env_flag_on("XE_TP_D2D");
    static const bool force_sc = env_flag_on("XE_TP_SCATTER");
    const bool use_sc = force_sc || (!force_d2d && M <= 1024);
    const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
    if (use_sc) {
        l0_.launch(k_tp_ar_scatter_, gx, 1u, 1u, 256u, 1u, 1u,
                   buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, n_elems, tp_.slot_stride);
    } else {
        const size_t dst_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2;
        for (int dst = 0; dst < size; ++dst) {
            if (dst != rank) l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[dst]) + dst_off, buf, (size_t)n_elems * 2);
        }
    }
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
    const int slot_arg = use_sc ? -1 : slot;
    l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, tp_.d_peer_bufs, tp_.d_epoch, slot_arg, rank, size, n_elems, tp_.slot_stride);
}

void Qwen3HybridEngine::enqueue_reduce_scatter(void* buf, int M) {
    const int H = local_.H, rank = shard_.rank, size = shard_.size;
    if (!tp_.p2p) {
        l0_.launch(k_rs_host_, 16, 1, 1, 256, 1, 1, buf, tp_.h_recv, tp_.h_flags,
                   tp_.d_epoch, tp_.h_err, rank, size, M, H, tp_.slot_stride);
        return;
    }
    static const bool force_sc = [] {
        const char* e = std::getenv("XE_Q3_RS_SCATTER");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    if (!force_sc && M >= 256) {
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        for (int dst = 0; dst < size; ++dst) {
            if (dst == rank) continue;
            const auto peer_rows = q3_rows(M, {dst, size});
            const size_t slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
            l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[dst]) + slot_off,
                    row_ptr(buf, peer_rows.begin, H),
                    (size_t)peer_rows.count * (size_t)H * 2u);
        }
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const auto own = q3_rows(M, shard_);
        const int n_elems = own.count * H;
        const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(buf, own.begin, H), tp_.d_peer_bufs, tp_.d_epoch,
                   slot, rank, size, n_elems, tp_.slot_stride);
        return;
    }
    const uint32_t gx = (((M + size - 1) / size) * H + 2047) / 2048;
    l0_.launch(k_rs_scatter_, gx, 1, 1, 256, 1, 1, buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, M, H, tp_.slot_stride);
    l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
    l0_.launch(k_rs_reduce_, gx, 1, 1, 256, 1, 1, buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, M, H, tp_.slot_stride);
}

// Row-parallel projection + TP communication. Under sequence-parallel P2P with
// BCS overlap, compute peer-owned rows first and transfer them on BCS while CCS
// projects our own rows, hiding PCIe reduce-scatter traffic behind XMX compute.
void Qwen3HybridEngine::launch_row_proj_and_comm(const Q3PackedLinear& lin, void* x, void* out, int M,
                                                 bool prequant, bool sp) {
    static const bool allow_rs_overlap = [] {
        const char* e = std::getenv("XE_Q3_RS_OVERLAP");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    if (allow_rs_overlap && sp && tp_.overlap && tp_.p2p && shard_.size == 2 && M % 256 == 0) {
        const int rank = shard_.rank, size = shard_.size, H = local_.H;
        const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        if (prequant) launch_dense_linear_prequant(lin, row_ptr(out, other.begin, H), other.count, other.begin);
        else          launch_dense_linear(lin, row_ptr(x, other.begin, lin.K), row_ptr(out, other.begin, H), other.count);

        const size_t slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
        void* peer_dst = static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + slot_off;
        const uint32_t ev = (uint32_t)tp_.copies.size() * 2u;
        tp_.copies.push_back({peer_dst, row_ptr(out, other.begin, H), (size_t)other.count * (size_t)H * 2u});
        l0_.ccs_barrier_signal(l0_.copy_event(ev));

        if (prequant) launch_dense_linear_prequant(lin, row_ptr(out, own.begin, H), own.count, own.begin);
        else          launch_dense_linear(lin, row_ptr(x, own.begin, lin.K), row_ptr(out, own.begin, H), own.count);

        l0_.ccs_wait(l0_.copy_event(ev + 1u));
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const int n_elems = own.count * H;
        const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(out, own.begin, H), tp_.d_peer_bufs, tp_.d_epoch,
                   slot, rank, size, n_elems, tp_.slot_stride);
        return;
    }
    if (prequant) launch_dense_linear_prequant(lin, out, M);
    else          launch_dense_linear(lin, x, out, M);
    if (sp) enqueue_reduce_scatter(out, M);
    else    enqueue_allreduce(out, M);
}

void Qwen3HybridEngine::enqueue_gather(int M) {
    const int H = local_.H, rank = shard_.rank, size = shard_.size;
    if (!tp_.p2p) {
        l0_.launch(k_ag_host_, 16, 1, 1, 256, 1, 1, d_norm_, tp_.h_ag, tp_.h_flags,
                   tp_.d_epoch, tp_.h_err, rank, size, M, H, tp_.slot_stride);
        return;
    }
    const uint32_t gx = (((M + size - 1) / size) * H + 2047) / 2048;
    l0_.launch(k_ag_rows_, gx, 1, 1, 256, 1, 1, d_norm_, tp_.d_peer_norms, rank, size, M, H);
    l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
}

// Both ranks need all normalized rows for their column-parallel projection. The
// copy engine sends owned rows while CCS projects those very rows (read/read).
void Qwen3HybridEngine::launch_from_norm(const Q3PackedLinear& lin, void* out, int M, bool gather) {
    if (!gather || !tp_.overlap || M % 256 != 0) {
        if (gather) enqueue_gather(M);
        launch_dense_linear(lin, d_norm_, out, M);
        return;
    }
    const int rank = shard_.rank, H = local_.H;
    const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
    auto* src = row_ptr(d_norm_, own.begin, H);
    auto* dst = row_ptr(tp_.p2p ? tp_.peer_norm : tp_.h_ag, own.begin, H);
    const uint32_t ev = (uint32_t)tp_.copies.size() * 2;
    tp_.copies.push_back({dst, src, (size_t)own.count * H * 2});
    l0_.ccs_barrier_signal(l0_.copy_event(ev));
    launch_dense_linear(lin, src, row_ptr(out, own.begin, lin.N), own.count);
    l0_.ccs_wait(l0_.copy_event(ev + 1));
    if (tp_.p2p) {
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, shard_.size);
    } else {
        l0_.launch(k_barrier_host_, 1, 1, 1, 1, 1, 1, tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, shard_.size);
        l0_.h2d(row_ptr(d_norm_, other.begin, H), row_ptr(tp_.h_ag, other.begin, H), (size_t)other.count * H * 2);
    }
    launch_dense_linear(lin, row_ptr(d_norm_, other.begin, H), row_ptr(out, other.begin, lin.N), other.count);
}

// The GDN recurrence over M tokens. For 2 <= M <= 16 q, k and the gates are staged once per work-group and each
// sub-group updates four state rows; the arithmetic and its order match the one-row kernel that M == 1 and unchunked
// prefill use, so a verify batch, its commit and serial decode agree bit for bit.
void Qwen3HybridEngine::enqueue_gdn_step(const Q3LayerWeights& lw, void* ab_ptr, int ab_stride, int M,
                                         int commit_state, int write_out) {
    const int Hk = local_.Hk, Hv = local_.Hv;
    if (M >= 2 && M <= max_decode_batch_) {
        l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                   d_qkv_conv_, ab_ptr, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                   M, Hk, Hv, ab_stride, commit_state, write_out);
    } else {
        l0_.launch(k_gdn_step_, (uint32_t)Hv, (uint32_t)(cfg_.gdn_v_head_dim / 8), 1, 128, 1, 1,
                   d_qkv_conv_, ab_ptr, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                   M, Hk, Hv, ab_stride, commit_state, write_out);
    }
}

void Qwen3HybridEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head, bool is_verify) {
    const int H = cfg_.hidden_size;
    const int Hq = local_.Hq;
    const int Hkv = local_.Hkv;
    const int D = local_.D;
    const int I = local_.I;
    const int gqa = Hq / Hkv;
    const int Hv = local_.Hv;
    const int hv_d = local_.hv_d();
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    int commit_flag = is_verify ? 0 : 1;
    const bool chunked_gdn = !is_verify && wy_sub_ > 0 && M >= 64;
    const bool sp = tp_.active_sp;
    const Q3Range own = sp ? q3_rows(M, shard_) : Q3Range{0, M};
    auto* own_hidden = row_ptr(d_hidden_, own.begin, H);
    auto* own_norm = row_ptr(d_norm_, own.begin, H);
    static const bool disable_fused_actq = (std::getenv("XE_NO_FUSED_ACTQ") != nullptr &&
                                            std::atoi(std::getenv("XE_NO_FUSED_ACTQ")) != 0);
    const bool can_fuse_pre = !disable_fused_actq && (M > max_decode_batch_);
    auto dpas_safe_lin = [](const Q3PackedLinear& lin) {
        const int64_t bound = (lin.bits == 3) ? 8192LL : 16384LL;
        return (int64_t)lin.K * bound <= (int64_t)INT32_MAX;
    };

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        int tap_idx = -1;
        if (l > 0 && d_aux_taps_ != nullptr) {
            for (int ti = 0; ti < (int)aux_tap_layers_.size(); ++ti) {
                if (aux_tap_layers_[ti] == l - 1) { tap_idx = ti; break; }
            }
        }
        const Q3PackedLinear& first_lin = lw.is_linear ? lw.in_proj_qkvz : lw.qkv_gate_proj;
        const bool first_single = !lw.is_linear || lw.ab_fused;
        const bool fuse_in = can_fuse_pre && (!sp || l == 0) && first_single && tap_idx < 0 &&
                             first_lin.had_block == 128 && (H % 128 == 0) && dpas_safe_lin(first_lin);

        if (fuse_in) {
            if (l == 0) {
                l0_.launch(k_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_hidden_, lw.input_layernorm, first_lin.signs, d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_hidden_, d_mlp_out_, lw.input_layernorm, first_lin.signs, d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            }
        } else if (l == 0) {
            l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else if (tap_idx >= 0) {
            int num_taps = (int)aux_tap_layers_.size();
            l0_.launch(k_add_rmsnorm_1pw_tap_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_,
                       d_aux_taps_, H, tap_idx, num_taps, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)own.count, 1, 1, 256, 1, 1,
                       own_hidden, row_ptr(d_mlp_out_, own.begin, H), lw.input_layernorm, own_norm, H, cfg_.rms_norm_eps);
        }

        if (lw.is_linear) {
            int qkvz_stride = c_qkv_ + hv_d;
            void* ab_ptr = nullptr;
            int ab_stride = 2 * Hv;
            int conv_ab_off = 0, conv_ab_dim = 0;
            if (lw.ab_fused) {
                qkvz_stride = c_qkv_ + hv_d + 2 * Hv;
                if (fuse_in) launch_dense_linear_prequant(lw.in_proj_qkvz, d_qkvz_, M);
                else         launch_from_norm(lw.in_proj_qkvz, d_qkvz_, M, sp && l > 0);
                ab_ptr = static_cast<uint16_t*>(d_qkvz_) + (c_qkv_ + hv_d);
                ab_stride = qkvz_stride;
                conv_ab_off = c_qkv_ + hv_d;
                conv_ab_dim = 2 * Hv;
            } else {
                launch_from_norm(lw.in_proj_qkvz, d_qkvz_, M, sp && l > 0);
                ab_ptr = is_verify ? lw.ab_save : d_ab_;
                launch_dense_linear(lw.in_proj_ab, d_norm_, ab_ptr, M);
            }

            const bool fuse_gdn = can_fuse_pre && lw.gdn_out_proj.had_block == 128 && dpas_safe_lin(lw.gdn_out_proj);
            if (chunked_gdn) {
                enqueue_gdn_chunked(lw, M, ab_ptr, ab_stride, qkvz_stride, fuse_gdn);
                launch_row_proj_and_comm(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M, fuse_gdn, sp);
            } else {
                if (is_verify) {
                    l0_.launch(k_gdn_conv_verify_, (uint32_t)((c_qkv_ + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, lw.raw_qkv_save, lw.ab_save,
                               d_positions_, c_qkv_, qkvz_stride, conv_ab_off, conv_ab_dim);
                } else {
                    const int commit_ring = 1, save_raw = 0;
                    l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                               d_positions_, M, c_qkv_, qkvz_stride, conv_ab_off, conv_ab_dim,
                               commit_ring, save_raw);
                }

                const int write_out = 1;
                enqueue_gdn_step(lw, ab_ptr, ab_stride, M, commit_flag, write_out);

                if (fuse_gdn) {
                    l0_.launch(k_gdn_norm_gate_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_gdn_o_, d_qkvz_, lw.gdn_norm_w, lw.gdn_out_proj.signs,
                               d_xi8_, d_sx_, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
                } else {
                    l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)M, 1, 16, 1, 1,
                               d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
                }
                launch_row_proj_and_comm(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M, fuse_gdn, sp);
            }
        } else {
            if (fuse_in) launch_dense_linear_prequant(lw.qkv_gate_proj, d_qkv_gate_, M);
            else         launch_from_norm(lw.qkv_gate_proj, d_qkv_gate_, M, sp && l > 0);

            const bool kv_int8 = kv_quant_ == Q3KvQuant::Int8;
            if (kv_int8) {
                l0_.launch(k_qkv_gate_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                           Hq, Hkv, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_qkv_gate_rope_, (uint32_t)(M >= 16 ? (Hq + Hkv + 7) / 8 : Hq + Hkv), (uint32_t)M, 1, M >= 16 ? 128 : 16, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
            }

            if (M > max_decode_batch_) {
                // Dense (causal, every key) mode of the XMX prefill; it never reads the sparse-union buffers.
                const int dense = 0;
                for (int head_base = 0; head_base < gqa; head_base += 8) {
                    if (kv_int8) {
                        l0_.launch(k_attn_pre_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                                   d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_dummy_, d_dummy_, d_dummy_,
                                   d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
                    } else {
                        l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                                   d_q_, lw.k_cache, lw.v_cache, d_dummy_, d_dummy_, d_dummy_,
                                   d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
                    }
                }
            } else {
                // One launch for all M causal query rows; each row splits its own history the way serial decode does.
                const int sliding_window = 0, ring_cap = 0;
                if (kv_int8) {
                    l0_.launch(k_attn_dec_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                               (uint32_t)(gqa * 16), 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_,
                               Hq, Hkv, D, num_splits, sliding_window, ring_cap, attn_scale);
                } else if (is_verify && M >= 2 && M <= 8 && k_attn_verify_shared_kv_ != nullptr) {
                    l0_.launch(k_attn_verify_shared_kv_, (uint32_t)num_splits, (uint32_t)Hkv,
                               (uint32_t)((M + 1) / 2), 96, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_, M, num_splits, attn_scale);
                } else {
                    l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                               (uint32_t)(gqa * 16), 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_,
                               Hq, Hkv, D, num_splits, sliding_window, ring_cap, attn_scale);
                }
                if (num_splits > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
                }
            }

            const bool fuse_attn = can_fuse_pre && lw.attn_o_proj.had_block == 128 &&
                                   ((Hq * D) % 128 == 0) && dpas_safe_lin(lw.attn_o_proj);
            if (fuse_attn) {
                l0_.launch(k_attn_gate_mul_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_attn_out_, d_gate_, lw.attn_o_proj.signs, d_xi8_, d_sx_, Hq * D);
            } else {
                l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                           d_attn_out_, d_gate_, Hq * D);
            }
            launch_row_proj_and_comm(lw.attn_o_proj, d_attn_out_, d_o_out_, M, fuse_attn, sp);
        }

        const bool fuse_mlp_in = can_fuse_pre && !sp && lw.mlp_gate_up.had_block == 128 &&
                                 (H % 128 == 0) && dpas_safe_lin(lw.mlp_gate_up);
        if (fuse_mlp_in) {
            l0_.launch(k_add_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_o_out_, lw.post_attention_layernorm, lw.mlp_gate_up.signs,
                       d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            launch_dense_linear_prequant(lw.mlp_gate_up, d_mlp_gu_, M);
        } else {
            l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)own.count, 1, 1, 256, 1, 1,
                       own_hidden, row_ptr(d_o_out_, own.begin, H), lw.post_attention_layernorm, own_norm, H, cfg_.rms_norm_eps);
            launch_from_norm(lw.mlp_gate_up, d_mlp_gu_, M, sp);
        }

        const bool fuse_mlp_act = can_fuse_pre && lw.mlp_down.had_block == 128 &&
                                  (I % 128 == 0) && dpas_safe_lin(lw.mlp_down);
        if (fuse_mlp_act) {
            l0_.launch(k_silu_mul_fwht_, (uint32_t)M, 1, 1, 512, 1, 1,
                       d_mlp_gu_, lw.mlp_down.signs, d_xi8_, d_sx_, I);
        } else {
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
        }
        launch_row_proj_and_comm(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, fuse_mlp_act, sp);
    }

    if (!compute_lm_head) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)own.count, 1, 256, 1, 1,
                   own_hidden, row_ptr(d_mlp_out_, own.begin, H), H);
        return;
    }

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hid = (M <= max_decode_batch_)
                   ? d_hidden_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    void* lm_mlp = (M <= max_decode_batch_)
                   ? d_mlp_out_
                   : static_cast<void*>(static_cast<uint16_t*>(d_mlp_out_) + (size_t)(M - 1) * H);
    if (!sp || own.begin + own.count == M)
        l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    if (M > max_decode_batch_ && cfg_.has_mtp && M > 1 && !sp) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)(M - 1), 1, 256, 1, 1,
                   d_hidden_, d_mlp_out_, H);
    }
    if (sp) enqueue_gather(1); // floor partition: last rank owns the single final row.
    project_head(d_norm_, d_logits_, lm_M);
    if (shard_.size > 1) {
        enqueue_top64(d_logits_, lm_M);
    } else {
        if (!lm_scales_)
            l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
                       d_logits_, d_wg_max_val_, d_wg_max_idx_, vocab_.count, num_lm_wg_);
        l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    }
}

void Qwen3HybridEngine::project_head(void* hidden, void* logits, int rows) {
    const uint32_t gx = (vocab_.count + 127) / 128;
    if (lm_scales_) {
        // qwen4_i8_lm_head_row_w8a16 holds up to 8 rows in float8 accumulators; slice M > 8 cleanly.
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int mr = std::min(8, rows - r0);
            void* h_ptr  = static_cast<uint16_t*>(hidden) + (size_t)r0 * local_.H;
            void* l_ptr  = static_cast<float*>(logits) + (size_t)r0 * vocab_.count;
            void* mv_ptr = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * gx;
            void* mi_ptr = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * gx;
            l0_.launch(k_lm_head_i8_, gx, 1, 1, 128, 1, 1, h_ptr, lm_head_, lm_scales_, l_ptr,
                       mv_ptr, mi_ptr, mr, vocab_.count, local_.H);
        }
    } else {
        l0_.launch(k_lm_head_xmx_, gx, 1, 1, 64, 1, 1, hidden, lm_head_, logits, rows, vocab_.count, local_.H, 0.0f);
    }
}

void Qwen3HybridEngine::enqueue_top64(void* logits, int rows) {
    const int chunks = (vocab_.count + 2047) / 2048;
    l0_.launch(k_top64_s1_, (chunks + 3) / 4, rows, 1, 64, 1, 1,
               logits, d_topk_part_val_, d_topk_part_idx_, vocab_.count, chunks);
    l0_.launch(k_top64_s2_, 1, rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, chunks, 64);
    l0_.d2h(h_top64_val_, d_topk_val_, (size_t)rows * 64 * sizeof(float));
    l0_.d2h(h_top64_idx_, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
}

// Records upload -> forward -> next-token readback. Single GPU writes up to max_decode_batch_ tokens in h_graph_out_;
// TP ranks write rank-local top-64 into h_top64_val_ / h_top64_idx_.
ze_command_list_handle_t Qwen3HybridEngine::record_step(int M, int bucket, bool compute_lm_head, bool is_verify,
                                                        const int* h_tok, const int* h_pos) {
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_tok, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_pos, (size_t)M * sizeof(int));
    // Split-attention work grows with the position: one recorded graph per bucket.
    enqueue_step_body(M, q3_bucket_splits(kv_quant_, bucket), compute_lm_head, is_verify);
    if (compute_lm_head && shard_.size == 1) {
        const int lm_M = (M <= max_decode_batch_) ? M : 1;
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)lm_M * sizeof(int));
    }
    l0_.end_record(cl);
    return cl;
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_step(int M, int bucket, bool is_verify) {
    invalidate_step_graphs();
    auto& cl = graph_step_[is_verify][M][bucket];
    if (!cl) cl = record_step(M, bucket, true, is_verify, h_graph_tok_, h_graph_pos_);
    return cl;
}

void Qwen3HybridEngine::invalidate_step_graphs() {
    const int mode = int(use_dpas_m1_) + 2 * int(verify_w4a8_);
    if (mode == graph_mode_) return;
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    for (auto& verify : graph_step_)
        for (auto& row : verify)
            for (auto& cl : row) { l0_.destroy_recorded(cl); cl = nullptr; }
    graph_mode_ = mode;
}

void Qwen3HybridEngine::set_gemm_numerics(bool verify_w4a8, bool dpas_m1) {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    for (Qwen3HybridEngine* e : ranks) {
        e->verify_w4a8_ = verify_w4a8;
        e->use_dpas_m1_ = dpas_m1;
        e->invalidate_step_graphs();
    }
}

std::string Qwen3HybridEngine::ts_tag(const std::string& step) const {
    if (shard_.size == 1) return step;
    return "TP" + std::to_string(shard_.size) + " r" + std::to_string(shard_.rank) + " " + step;
}

// Replays the accepted tokens' GDN state update from the verify step's saved projections.
void Qwen3HybridEngine::enqueue_commit(int n_commit) {
    const int Hv = local_.Hv;
    int commit_ring = 1, save_raw = 0, commit_state = 1, write_out = 0;
    int ab_stride_save = 2 * Hv;
    int z0 = 0;
    for (const auto& lw : layers_) {
        if (!lw.is_linear) continue;
        // The serial conv kernel owns the ring update: it is safe for any number of accepted tokens.
        l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                   lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                   d_positions_, n_commit, c_qkv_, c_qkv_, z0, z0, commit_ring, save_raw);
        enqueue_gdn_step(lw, lw.ab_save, ab_stride_save, n_commit, commit_state, write_out);
    }
}

void Qwen3HybridEngine::drain_deferred() {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    for (Qwen3HybridEngine* e : ranks) {
        if (e->commit_seq_ != 0) {
            e->l0_.wait_submission(e->commit_seq_);
            e->commit_seq_ = 0;
        }
    }
}

void Qwen3HybridEngine::commit_gdn_state(int pos0, int n_commit, bool defer) {
    if (n_commit <= 0 || n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_gdn_state n_commit out of range");
    }
    drain_deferred();
    // The GDN state is per rank (no all-reduce), so every rank commits its own heads, all at once.
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    if (use_graph_replay_ && !l0_.ts_enabled_) {
        for (Qwen3HybridEngine* e : ranks) {
            if (e->imm_dirty_) { e->l0_.sync(); e->imm_dirty_ = false; }
            if (e->graph_commit_[n_commit] == nullptr) {
                auto cl = e->l0_.begin_record();
                e->l0_.h2d(e->d_positions_, e->h_graph_pos_, sizeof(int));
                e->enqueue_commit(n_commit);
                e->l0_.end_record(cl);
                e->graph_commit_[n_commit] = cl;
            }
            e->h_graph_pos_[0] = pos0;
            e->l0_.submit_recorded(e->graph_commit_[n_commit]);
            if (defer) e->commit_seq_ = e->l0_.defer_last_submission();
        }
        if (!defer) {
            for (Qwen3HybridEngine* e : ranks) e->l0_.sync_queue();
        }
        return;
    }
    for (Qwen3HybridEngine* e : ranks) {
        int rslot = (e->host_ring_idx_++ & 255) * e->max_batch_;
        if (e->host_ring_idx_ % 256 == 0) e->l0_.sync();
        int* hp = e->h_positions_ + rslot;
        hp[0] = pos0;
        if (e->l0_.ts_enabled_) { e->l0_.sync(); e->l0_.ts_begin(); }
        const auto t0 = std::chrono::steady_clock::now();
        e->l0_.h2d(e->d_positions_, hp, sizeof(int));
        e->enqueue_commit(n_commit);
        e->l0_.sync();
        e->imm_dirty_ = false;
        if (e->l0_.ts_enabled_) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            e->l0_.ts_dump(e->ts_tag("commit n=" + std::to_string(n_commit)).c_str(), wall_ms);
        }
    }
}

void Qwen3HybridEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                      int* out_next_tokens, bool compute_lm_head,
                                      float* dump_last_logits, bool is_verify) {
    drain_deferred();
    eval_prefill_rows_ = 0;
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("Qwen3HybridEngine::forward_batch M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    if (is_verify && M > max_decode_batch_) {
        throw std::runtime_error("Qwen3HybridEngine verify requires M <= " + std::to_string(max_decode_batch_));
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in forward_batch must be contiguous and increasing");
        }
    }
    if (!peers_.empty()) {
        forward_batch_tp(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, is_verify);
        return;
    }

    const int bucket = q3_split_bucket(positions[M - 1]);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_;
    const bool replay_m1 = replay && M == 1 && !is_verify;
    const bool replay_verify = replay && is_verify && M <= max_decode_batch_;
    if (replay_m1 || replay_verify) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t cl = get_or_record_step(M, bucket, is_verify);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits,
                    static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }

    // XE_SERVE_TS_PROFILE=1: per-kernel device timestamps for this step (graph replay is off).
    if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }
    const auto t_step0 = std::chrono::steady_clock::now();
    auto ts_report = [&]() {
        if (!l0_.ts_enabled_) return;
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, (int)is_verify);
        l0_.ts_dump(tag, wall_ms);
    };

    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    int lm_M = (M <= max_decode_batch_) ? M : 1;

    imm_dirty_ = true;
    enqueue_step_body(M, q3_bucket_splits(kv_quant_, bucket), compute_lm_head, is_verify);

    if (!compute_lm_head) {
        if (!is_verify) eval_prefill_rows_ = M;
        if (l0_.ts_enabled_) { l0_.sync(); imm_dirty_ = false; ts_report(); }
        return;
    }

    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (dump_last_logits != nullptr) {
        l0_.d2h(dump_last_logits,
                static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    ts_report();
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

// Every rank's command list is recorded before any is submitted: the all-reduce kernels spin on their peers, so no
// rank may start while the host is still building another rank's work.
void Qwen3HybridEngine::forward_batch_tp(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                         bool compute_lm_head, float* dump_last_logits, bool is_verify) {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());

    const int bucket = q3_split_bucket(positions[M - 1]);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_;
    const bool replay_m1 = replay && M == 1 && !is_verify;
    const bool replay_verify = replay && is_verify && M <= max_decode_batch_;
    const bool one_shot = !(replay_m1 || replay_verify);

    std::vector<ze_command_list_handle_t> lists(ranks.size(), nullptr);
    const auto t_step0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < ranks.size(); ++r) {
        Qwen3HybridEngine& e = *ranks[r];
        if (e.l0_.dma_fault_poisoned_) throw std::runtime_error("Qwen3 TP device submission failed; restart the server");
        e.tp_.active_sp = tp_.sp && M > max_decode_batch_ && aux_tap_layers_.empty() && !cfg_.has_mtp;
        e.tp_.copies.clear();
        e.verify_w4a8_ = verify_w4a8_;
        e.use_dpas_m1_ = use_dpas_m1_;
        if (e.imm_dirty_) { e.l0_.sync(); e.imm_dirty_ = false; }
        int* ht = e.h_graph_tok_;
        int* hp = e.h_graph_pos_;
        if (one_shot) {
            const int rslot = (e.host_ring_idx_++ & 255) * e.max_batch_;
            ht = e.h_tok_ids_ + rslot;
            hp = e.h_positions_ + rslot;
        }
        for (int i = 0; i < M; ++i) {
            ht[i] = tok_ids[i];
            hp[i] = positions[i];
        }
        if (one_shot) {
            e.l0_.ts_begin(); // every rank has its own event pool; no-op without XE_SERVE_TS_PROFILE=1
            lists[r] = e.record_step(M, bucket, compute_lm_head, is_verify, ht, hp);
        } else {
            lists[r] = e.get_or_record_step(M, bucket, is_verify);
        }
    }
    const size_t copies = tp_.copies.size();
    for (auto* e : ranks) {
        if (e->tp_.copies.size() != copies) throw std::logic_error("Qwen3 TP gather schedule mismatch");
        for (size_t i = 0; i < 2 * copies; ++i) e->l0_.event_host_reset(e->l0_.copy_event((uint32_t)i));
    }
    try {
        for (size_t r = 0; r < ranks.size(); ++r) ranks[r]->l0_.submit_recorded(lists[r]);
        // Interleave the two BCS streams, so queue backpressure on one GPU
        // cannot prevent its peer from receiving the matching copy command.
        for (size_t i = 0; i < copies; ++i) {
            for (auto* e : ranks) {
                auto& rt = e->l0_;
                const auto& c = e->tp_.copies[i];
                auto ready = rt.copy_event((uint32_t)(2 * i));
                ze_check(zeCommandListAppendMemoryCopy(rt.copy_cl_, c.dst, c.src, c.bytes,
                                                       rt.copy_event((uint32_t)(2 * i + 1)), 1, &ready),
                         "Qwen3 BCS all-gather");
            }
        }
        for (auto* e : ranks) e->l0_.sync_queue();
    } catch (...) {
        // A CCS list may wait on a BCS command that failed to submit. Never
        // drain such a list indefinitely or free memory still visible to DMA.
        for (auto* e : ranks) e->l0_.dma_fault_poisoned_ = true;
        throw;
    }
    if (one_shot) {
        if (l0_.ts_enabled_) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, (int)is_verify);
            // All ranks ran at once: a rank's all-reduce time includes waiting for the slower one.
            for (Qwen3HybridEngine* e : ranks) e->l0_.ts_dump(e->ts_tag(tag).c_str(), wall_ms);
        }
        for (size_t r = 0; r < ranks.size(); ++r) ranks[r]->l0_.destroy_recorded(lists[r]);
    }
    // Sticky: once a rank gave up on its peer the collectives are out of step for good.
    for (Qwen3HybridEngine* e : ranks) {
        if (e->tp_.h_err[0] != 0) {
            throw std::runtime_error("Qwen3 TP all-reduce timed out waiting for a peer GPU; restart the server");
        }
    }

    if (!compute_lm_head) return;
    const int rows = M <= max_decode_batch_ ? M : 1;
    merge_candidates(rows, merged_val_, merged_idx_, out_next_tokens ? out_next_tokens + M - rows : nullptr);
    if (dump_last_logits) read_logits_rows(dump_last_logits, rows - 1, 1);
}

bool Qwen3HybridEngine::ensure_lm_head_i8() {
    if (lm_head_i8_w_ != nullptr) return true;
    if (shard_.rank != 0 || lm_head_ == nullptr) return false;
    if (const char* env = std::getenv("XE_BF16_LMH")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) return false;
    }
    const int H = cfg_.hidden_size;
    if ((H % 128) != 0) return false;
    const size_t v_pad = ((size_t)cfg_.vocab_size + 15u) & ~size_t(15);
    const size_t need_bytes = v_pad * (size_t)H + v_pad * sizeof(float);
    if (l0_.total_vram_bytes_ != 0 &&
        l0_.alloc_device_bytes_ + need_bytes + (256ULL << 20) > l0_.total_vram_bytes_) {
        std::fprintf(stderr, "[qwen3_hybrid] Skipping INT8 lm_head cache (tight VRAM: %.2f GiB / %.2f GiB)\n",
                     l0_.alloc_device_bytes_ / 1073741824.0, l0_.total_vram_bytes_ / 1073741824.0);
        return false;
    }
    drain_deferred();
    const uint16_t* src_rows = nullptr;
    std::vector<uint16_t> tmp;
    if (cfg_.tie_word_embeddings && !h_embed_tokens_.empty() && v_pad == (size_t)cfg_.vocab_size) {
        src_rows = h_embed_tokens_.data();
    } else if (vocab_.count < cfg_.vocab_size || lm_scales_ != nullptr) {
        // Vocab-sharded TP or W8A16 target head: read full BF16 rows from checkpoint safely.
        SafetensorsStore st;
        st.open_dir(model_dir_);
        const std::string hname = cfg_.tie_word_embeddings
            ? (st.has("model.language_model.embed_tokens.weight") ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight")
            : (st.has("lm_head.weight") ? "lm_head.weight" : "model.language_model.lm_head.weight");
        tmp = read_tv_bf16_2d(st, hname, cfg_.vocab_size, H);
        if (v_pad > (size_t)cfg_.vocab_size) tmp.resize(v_pad * (size_t)H, 0);
        st.close_all();
        src_rows = tmp.data();
    } else {
        tmp.assign(v_pad * (size_t)H, 0);
        l0_.d2h(tmp.data(), lm_head_, (size_t)cfg_.vocab_size * (size_t)H * sizeof(uint16_t));
        l0_.sync();
        src_rows = tmp.data();
    }
    Q3PackedLinear lin = upload_q3_i8_vnni(l0_, src_rows, (int)v_pad, H);
    lm_head_i8_w_ = lin.q_pack;
    lm_head_i8_sc_ = lin.d_row;
    return true;
}

void Qwen3HybridEngine::launch_mtp_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    if (lin.bits != 8) {
        launch_dense_linear(lin, x, out, M);
        return;
    }
    if ((lin.K % 128) != 0 || (lin.N % 16) != 0) {
        throw std::runtime_error("launch_mtp_linear INT8 requires K%128==0 and N%16==0");
    }
    l0_.launch(k_actq8_rows_, (uint32_t)M, 1, 1, 256, 1, 1, x, d_xi8_, d_sx_, lin.K);
    if (M <= 8) {
        if (lin.N >= 4096) {
            l0_.launch(k_df_i8_m8_nosplit_, (uint32_t)((lin.N + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        } else if (lin.N >= 1024) {
            l0_.launch(k_df_i8_m8_ks8_, (uint32_t)((lin.N + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        } else {
            l0_.launch(k_df_i8_m8_ks16_, (uint32_t)(lin.N / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        }
    } else {
        uint32_t lsz = (M >= 256) ? 512u : 256u;
        int m_tile = (int)(lsz >> 1);
        l0_.launch(k_i8_prefill_, (uint32_t)((lin.N + 255) / 256), (uint32_t)((M + m_tile - 1) / m_tile), 1,
                   lsz, 1, 1,
                   d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
    }
}

void Qwen3HybridEngine::enqueue_mtp_body(int M, int num_splits, bool from_target_h,
                                         bool compute_lm_head, bool /*compute_topk*/) {
    const int H = global_.H, Hq = global_.Hq, Hkv = global_.Hkv, D = global_.D, I = global_.I;
    const int gqa = Hq / Hkv;
    const float emb_scale = 1.0f;
    const float attn_scale = 1.0f / std::sqrt((float)D);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_mtp_embed_tmp_, H, emb_scale);

    void* h_src = from_target_h ? d_hidden_ : d_mtp_in_h_;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_embed_tmp_, d_mtp_pre_fc_norm_emb_, d_mtp_norm_pair_, H, cfg_.rms_norm_eps);
    void* norm_hid_slot = static_cast<uint16_t*>(d_mtp_norm_pair_) + (size_t)max_batch_ * H;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               h_src, d_mtp_pre_fc_norm_hid_, norm_hid_slot, H, cfg_.rms_norm_eps);
    const int n_taps = 2, r0 = 0, tap_rows = max_batch_;
    const uint32_t gx_cat = (uint32_t)(((2 * H / 8) + 63) / 64);
    l0_.launch(k_df_taps_gather_, gx_cat, (uint32_t)M, 1, 64, 1, 1,
               d_mtp_norm_pair_, d_mtp_concat_, H, n_taps, tap_rows, r0);
    launch_mtp_linear(mtp_fc_w_, d_mtp_concat_, d_mtp_in_h_, M);

    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_in_h_, mtp_layer_.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
    launch_mtp_linear(mtp_layer_.qkv_gate_proj, d_norm_, d_qkv_gate_, M);
    l0_.launch(k_qkv_gate_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 16, 1, 1,
               d_qkv_gate_, d_positions_, d_inv_freq_, mtp_layer_.q_norm, mtp_layer_.k_norm,
               d_q_, d_gate_, mtp_layer_.k_cache, mtp_layer_.v_cache, Hq, Hkv, cfg_.rms_norm_eps);

    if (M > max_decode_batch_) {
        const int dense = 0;
        for (int head_base = 0; head_base < gqa; head_base += 8) {
            l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                       d_q_, mtp_layer_.k_cache, mtp_layer_.v_cache, d_dummy_, d_dummy_, d_dummy_,
                       d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
        }
    } else {
        l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                   (uint32_t)(gqa * 16), 1, 1,
                   d_q_, mtp_layer_.k_cache, mtp_layer_.v_cache, d_positions_,
                   d_mid_o_, d_mid_ml_, d_attn_out_,
                   Hq, Hkv, D, num_splits, 0, 0, attn_scale);
        if (num_splits > 1) {
            l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
        }
    }
    l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_attn_out_, d_gate_, Hq * D);
    launch_mtp_linear(mtp_layer_.attn_o_proj, d_attn_out_, d_o_out_, M);

    l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_in_h_, d_o_out_, mtp_layer_.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);
    launch_mtp_linear(mtp_layer_.mlp_gate_up, d_norm_, d_mlp_gu_, M);
    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
               d_mlp_gu_, d_mlp_act_, I);
    launch_mtp_linear(mtp_layer_.mlp_down, d_mlp_act_, d_mlp_out_, M);
    l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_mtp_in_h_, d_mlp_out_, H);
    if (M > 1) {
        void* last_h = static_cast<uint16_t*>(d_mtp_in_h_) + (size_t)(M - 1) * H;
        l0_.d2d(d_mtp_in_h_, last_h, (size_t)H * sizeof(uint16_t));
    }

    if (!compute_lm_head) return;

    l0_.launch(k_rmsnorm_1pw_, 1, 1, 1, 256, 1, 1,
               d_mtp_in_h_, d_mtp_norm_w_, d_norm_, H, cfg_.rms_norm_eps);
    if (lm_head_i8_w_ != nullptr && k_lm_head_i8_vnni_ != nullptr) {
        l0_.launch(k_actq8_rows_, 1, 1, 1, 256, 1, 1, d_norm_, d_xi8_, d_sx_, H);
        const int nwg_i8 = (cfg_.vocab_size + 127) / 128;
        l0_.launch(k_lm_head_i8_vnni_, (uint32_t)nwg_i8, 1, 1, 128, 1, 1,
                   d_xi8_, d_sx_, lm_head_i8_w_, lm_head_i8_sc_, d_logits_,
                   d_wg_max_val_, d_wg_max_idx_, 1, cfg_.vocab_size, H);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, nwg_i8);
    } else {
        project_head(d_norm_, d_logits_, 1);
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, vocab_.count, num_lm_wg_);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    }
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_mtp_graph(int M, int bucket, bool from_target_h) {
    ze_command_list_handle_t& slot = from_target_h ? graph_mtp0_[M][bucket] : graph_mtp1_[bucket];
    if (slot != nullptr) return slot;
    ensure_lm_head_i8();
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_mtp_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_mtp_pos_, (size_t)M * sizeof(int));
    enqueue_mtp_body(M, q3_bucket_splits(Q3KvQuant::Bf16, bucket), from_target_h, /*compute_lm_head=*/true, /*compute_topk=*/false);
    l0_.d2h(h_mtp_out_, d_out_tok_, sizeof(int));
    l0_.end_record(cl);
    slot = cl;
    return slot;
}

void Qwen3HybridEngine::mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                                    int* out_next_token, bool compute_lm_head, bool compute_topk) {
    if (shard_.rank != 0 || !cfg_.has_mtp) {
        throw std::runtime_error("mtp_forward requires rank 0 with loaded MTP weights");
    }
    if (M < 1 || M > max_batch_ || (!from_target_h && M != 1)) {
        throw std::runtime_error("mtp_forward invalid M / from_target_h");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("mtp_forward token ID out of range");
        }
        int mp = positions[i] + cfg_.mtp_pos_shift;
        if (mp < 0 || mp >= max_seq_) {
            throw std::runtime_error("mtp_forward position out of range");
        }
    }

    const int bucket = q3_split_bucket(positions[M - 1] + cfg_.mtp_pos_shift);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_ && M <= max_decode_batch_;
    if (replay) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        if (commit_seq_ != 0 && commit_seq_ > l0_.synced_seq_) {
            // Drain only rank 0's commit before touching rank 0 graph state? Wait: h_mtp_tok_/h_mtp_pos_ are
            // separate from h_graph_pos_, and rank 0's in-order queue serializes commit_gdn_state before cl!
        }
        ze_command_list_handle_t cl = get_or_record_mtp_graph(M, bucket, from_target_h);
        for (int i = 0; i < M; ++i) {
            h_mtp_tok_[i] = tok_ids[i];
            h_mtp_pos_[i] = positions[i] + cfg_.mtp_pos_shift;
        }
        l0_.execute_recorded(cl);
        commit_seq_ = 0; // execute_recorded synced rank 0 queue past any rank-0 deferred commit
        if (out_next_token) *out_next_token = h_mtp_out_[0];
        return;
    }

    drain_deferred();
    if (compute_lm_head) ensure_lm_head_i8();
    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i] + cfg_.mtp_pos_shift;
    }
    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));
    imm_dirty_ = true;
    enqueue_mtp_body(M, q3_bucket_splits(Q3KvQuant::Bf16, bucket), from_target_h, compute_lm_head, compute_topk);
    if (!compute_lm_head) {
        if (l0_.ts_enabled_) { l0_.sync(); imm_dirty_ = false; }
        return;
    }
    l0_.d2h(h_out_tok_, d_out_tok_, sizeof(int));
    l0_.sync();
    imm_dirty_ = false;
    if (out_next_token) *out_next_token = h_out_tok_[0];
}

void Qwen3HybridEngine::enable_aux_taps(const std::vector<int>& layer_ids) {
    if (shard_.rank != 0) {
        throw std::runtime_error("enable_aux_taps may only be called on rank 0");
    }
    for (int id : layer_ids) {
        if (id < 0 || id >= cfg_.num_layers - 1) {
            throw std::runtime_error("Aux tap layer_id out of supported range [0 .. num_layers-2]: " + std::to_string(id));
        }
    }
    if (aux_tap_layers_ == layer_ids) return;
    graph_mode_ = -1;
    invalidate_step_graphs();
    if (layer_ids.size() != aux_tap_layers_.size()) {
        void* replacement = layer_ids.empty() ? nullptr
            : l0_.alloc_device((size_t)max_batch_ * layer_ids.size() * local_.H * 2);
        l0_.free_device(d_aux_taps_, (size_t)max_batch_ * aux_tap_layers_.size() * local_.H * 2);
        d_aux_taps_ = replacement;
    }
    aux_tap_layers_ = layer_ids;
    graph_mode_ = -1;
    invalidate_step_graphs();
}

void Qwen3HybridEngine::merge_candidates(int rows, float* vals, int* ids, int* next) {
    std::vector<Topk64Shard> shards{{h_top64_val_, h_top64_idx_, vocab_.begin}};
    for (auto* e : peers_) shards.push_back({e->h_top64_val_, e->h_top64_idx_, e->vocab_.begin});
    merge_topk64(shards, rows, vals, ids, next);
}

void Qwen3HybridEngine::read_logits_rows(float* dst, int start, int rows) {
    auto start_copy = [&](Qwen3HybridEngine& e) {
        const size_t n = (size_t)rows * e.vocab_.count;
        if (!e.h_logits_stage_)
            e.h_logits_stage_ = static_cast<float*>(e.l0_.alloc_host_cached((size_t)e.max_decode_batch_ * e.vocab_.count * sizeof(float)));
        e.l0_.d2h(e.h_logits_stage_, static_cast<float*>(e.d_logits_) + (size_t)start * e.vocab_.count,
                  n * sizeof(float));
    };
    auto finish_copy = [&](Qwen3HybridEngine& e) {
        e.l0_.sync();
        for (int m = 0; m < rows; ++m)
            std::copy_n(e.h_logits_stage_ + (size_t)m * e.vocab_.count, e.vocab_.count,
                        dst + (size_t)m * cfg_.vocab_size + e.vocab_.begin);
    };
    start_copy(*this);
    for (auto* e : peers_) start_copy(*e);
    finish_copy(*this);
    for (auto* e : peers_) finish_copy(*e);
}

void Qwen3HybridEngine::read_all_logits(float* dst, int rows) {
    if (rows < 1 || rows > max_decode_batch_) throw std::runtime_error("Qwen3: invalid logits row count");
    if (peers_.empty()) {
        l0_.d2h(dst, d_logits_, (size_t)rows * vocab_.count * sizeof(float));
        l0_.sync();
        return;
    }
    read_logits_rows(dst, 0, rows);
}

void Qwen3HybridEngine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    if (shard_.size != 1 || !peers_.empty()) {
        throw std::runtime_error("Fail-closed: prefill all-row logits require a single Qwen3Hybrid engine");
    }
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest compute_lm_head=false forward");
    }
    if (rows > max_decode_batch_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)row0 * local_.H;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)rows, 1, 1, 256, 1, 1,
               hid, final_norm_, d_norm_, local_.H, cfg_.rms_norm_eps);
    project_head(d_norm_, d_logits_, rows);
    l0_.d2h(dst, d_logits_, (size_t)rows * vocab_.count * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen3HybridEngine::draft_candidates(void* hidden, void* local_logits, int rows, int k, void* vals, void* ids) {
    const size_t bytes = (size_t)rows * local_.H * 2;
    if (!h_draft_input_)
        h_draft_input_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)max_decode_batch_ * local_.H * 2));
    l0_.d2h(h_draft_input_, hidden, bytes);
    l0_.sync();
    project_head(hidden, local_logits, rows);
    enqueue_top64(local_logits, rows);
    for (auto* e : peers_) {
        if (!e->d_draft_input_) {
            e->d_draft_input_ = e->l0_.alloc_device((size_t)max_decode_batch_ * local_.H * 2);
            e->d_draft_logits_ = e->l0_.alloc_device((size_t)max_decode_batch_ * e->vocab_.count * sizeof(float));
        }
        e->l0_.h2d(e->d_draft_input_, h_draft_input_, bytes);
        e->project_head(e->d_draft_input_, e->d_draft_logits_, rows);
        e->enqueue_top64(e->d_draft_logits_, rows);
    }
    l0_.sync();
    for (auto* e : peers_) e->l0_.sync();
    float v[kQ3MaxVerifyRows * 64]; int i[kQ3MaxVerifyRows * 64];
    merge_candidates(rows, v, i, nullptr);
    for (int m = 0; m < rows; ++m) {
        std::copy_n(v + m * 64, k, h_top64_val_ + m * k);
        std::copy_n(i + m * 64, k, h_top64_idx_ + m * k);
    }
    l0_.h2d(vals, h_top64_val_, (size_t)rows * k * sizeof(float));
    l0_.h2d(ids, h_top64_idx_, (size_t)rows * k * sizeof(int));
}

void Qwen3HybridEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_decode_batch_ || K < 1 || K > 64) {
        throw std::runtime_error("read_topk_logits invalid rows/K");
    }
    if (!peers_.empty()) {
        for (int m = 0; m < rows; ++m) {
            std::copy_n(merged_val_ + m * 64, K, out_val + m * K);
            std::copy_n(merged_idx_ + m * 64, K, out_idx + m * K);
        }
        return;
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    int n_cand = num_wg * K;
    l0_.launch(k_topk_s2_, 1, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * K * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * K * sizeof(int));
    l0_.sync();
}

Qwen3HybridTPGroup::Qwen3HybridTPGroup(const std::vector<int>& device_indices, bool force_spirv,
                                       const std::string& kernel_dir, const std::string& model_dir,
                                       int max_seq, int prefill_chunk, Q3KvQuant kv_quant,
                                       const std::string& mtp_weights_path) {
    const int size = (int)device_indices.size();
    if (size < 2) throw std::runtime_error("Qwen3HybridTPGroup needs at least 2 devices");
    for (int r = 0; r < size; ++r) {
        ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s_[0]->context_;
        l0s_.push_back(std::make_unique<L0Runtime>(device_indices[r], shared_ctx));
        if (force_spirv) l0s_[r]->force_spirv_ = true;
    }
    void* h_tp_host_recv = nullptr;
    void* h_tp_host_flags = nullptr;
    try {
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            if (i != j && !L0Runtime::can_access_peer(*l0s_[i], *l0s_[j])) peer_p2p_ = false;
        }
    }
    if (const char* np = std::getenv("XE_TP_NO_P2P")) {
        if (np[0] != '\0' && std::strcmp(np, "0") != 0) peer_p2p_ = false;
    }
    std::fprintf(stderr, "[Qwen3-TP%d] Shared L0 context initialized across %d GPUs (path=%s)\n", size, size,
                 peer_p2p_ ? "direct P2P VRAM" : "GPU-direct Host USM WC (zero CPU sync, non-P2P)");

    // Keep the collective shapes identical even on cards with different VRAM.
    uint64_t min_vram = 0;
    for (const auto& rt : l0s_) {
        if (rt->total_vram_bytes_ != 0) min_vram = min_vram ? std::min(min_vram, rt->total_vram_bytes_) : rt->total_vram_bytes_;
    }
    for (int r = 0; r < size; ++r) {
        const int chunk = (r == 0) ? prefill_chunk : ranks_[0]->max_batch_;
        ranks_.push_back(std::make_unique<Qwen3HybridEngine>(*l0s_[r], kernel_dir, model_dir, max_seq, chunk,
                                                             kv_quant, Q3Shard{r, size}, min_vram,
                                                             (r == 0) ? mtp_weights_path : ""));
    }

    const ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    const size_t slot_stride = (size_t)ranks_[0]->tp_.slot_stride;
    const size_t recv_bytes = (size_t)2 * size * slot_stride * 2;
    // Enabled by default on 2-GPU TP (opt-out XE_Q3_TP_SP=0; disabled automatically when DFlash/MTP consumes full prompt hidden states).
    const char* sp_env = std::getenv("XE_Q3_TP_SP");
    const bool sp = (size == 2) && !(sp_env && std::strcmp(sp_env, "0") == 0);
    const char* bcs_env = std::getenv("XE_Q3_TP_BCS");
    bool overlap = sp && size == 2 && !(bcs_env && std::string(bcs_env) == "0");
    if (overlap) {
        for (auto& e : ranks_)
            if (!e->l0_.init_copy_engine(8u * e->cfg_.num_layers)) overlap = false;
    }
    for (auto& e : ranks_) {
        e->tp_.sp = sp;
        e->tp_.overlap = overlap;
    }
    std::fprintf(stderr, "[Qwen3-TP%d] head=%s vocab rows/rank=%d..%d; prefill=%s\n", size,
                 ranks_[0]->lm_scales_ ? "W8A16" : "BF16", ranks_[0]->vocab_.count, ranks_.back()->vocab_.count,
                 !sp ? "all-reduce" : overlap ? "RS/AG + aligned BCS AG/RS overlap" : "RS/AG");
    if (peer_p2p_) {
        std::vector<uint64_t> recv_ptrs, flag_ptrs, norms;
        std::vector<void*> recv;
        for (const auto& e : ranks_) {
            recv.push_back(e->tp_.d_recv);
            recv_ptrs.push_back(reinterpret_cast<uint64_t>(e->tp_.d_recv));
            flag_ptrs.push_back(reinterpret_cast<uint64_t>(e->tp_.d_flags));
            norms.push_back(reinterpret_cast<uint64_t>(e->d_norm_));
        }
        for (const auto& e : ranks_) {
            e->tp_.p2p = true;
            e->tp_.peer_recv = recv;
            for (ze_kernel_handle_t k : {e->k_tp_ar_small_, e->k_tp_ar_rows_, e->k_tp_ar_scatter_, e->k_tp_barrier_,
                                         e->k_tp_ar_reduce_, e->k_rs_scatter_, e->k_rs_reduce_, e->k_ag_rows_}) {
                if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(q3 tp)");
            }
            L0Runtime& rt = e->l0_;
            for (const auto& peer : ranks_) {
                if (sp) ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->d_norm_, slot_stride * 2),
                                 "zeContextMakeMemoryResident(q3 peer_norm)");
                ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->tp_.d_recv, recv_bytes),
                         "zeContextMakeMemoryResident(q3 peer_recv)");
                ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->tp_.d_flags, (size_t)size * sizeof(uint32_t)),
                         "zeContextMakeMemoryResident(q3 peer_flags)");
            }
            if (sp) {
                e->tp_.d_peer_norms = rt.alloc_device((size_t)size * sizeof(uint64_t));
                if (size == 2) e->tp_.peer_norm = ranks_[1 - e->shard_.rank]->d_norm_;
                rt.h2d(e->tp_.d_peer_norms, norms.data(), (size_t)size * sizeof(uint64_t));
                rt.sync();
            }
            rt.h2d(e->tp_.d_peer_bufs, recv_ptrs.data(), (size_t)size * sizeof(uint64_t));
            rt.h2d(e->tp_.d_peer_flags, flag_ptrs.data(), (size_t)size * sizeof(uint64_t));
            rt.sync();
        }
    } else {
        const size_t flag_bytes = (size_t)size * 64 * 32 * sizeof(uint32_t);
        h_tp_host_recv = l0s_[0]->alloc_host_wc(recv_bytes, 64);
        h_tp_host_flags = l0s_[0]->alloc_host_wc(flag_bytes, 64);
        void* h_ag = sp ? l0s_[0]->alloc_host_wc(2 * slot_stride * 2, 64) : nullptr;
        std::memset(h_tp_host_flags, 0, flag_bytes);
        for (const auto& e : ranks_) {
            e->tp_.h_recv = h_tp_host_recv;
            e->tp_.h_flags = h_tp_host_flags;
            e->tp_.h_ag = h_ag;
            for (ze_kernel_handle_t k : {e->k_tp_ar_host_small_, e->k_tp_ar_host_pipe_, e->k_rs_host_,
                                         e->k_ag_host_, e->k_barrier_host_}) {
                if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(q3 tp_host)");
            }
        }
    }
    for (int r = 1; r < size; ++r) ranks_[0]->peers_.push_back(ranks_[r].get());
    } catch (...) {
        ranks_.clear();
        if (l0s_[0]) {
            auto free_host_usm = [&](void*& p) {
                if (!p) return;
                try {
                    l0s_[0]->free_host(p);
                } catch (...) {
                }
                p = nullptr;
            };
            free_host_usm(h_tp_host_recv);
            free_host_usm(h_tp_host_flags);
        }
        for (int r = (int)l0s_.size() - 1; r >= 0; --r) l0s_[(size_t)r].reset();
        throw;
    }
}

Qwen3HybridTPGroup::~Qwen3HybridTPGroup() {
    // Confirm every rank drained before destroying any peer-visible allocation or the shared context.
    bool all_drained = true;
    for (auto& rt : l0s_) {
        if (rt && !rt->try_drain_for_teardown()) all_drained = false;
    }
    if (!all_drained) {
        for (auto& rt : l0s_) {
            if (rt) rt->dma_fault_poisoned_ = true;
        }
    }
    ranks_.clear();
    for (int r = (int)l0s_.size() - 1; r >= 0; --r) l0s_[(size_t)r].reset();
    l0s_.clear();
}

uint64_t Qwen3HybridTPGroup::alloc_device_bytes() const {
    uint64_t total = 0;
    for (const auto& rt : l0s_) total += rt->alloc_device_bytes_;
    return total;
}

} // namespace xe2
