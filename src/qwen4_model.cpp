// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_model.hpp"
#include "host_util.hpp"
#include "vram_reserve.hpp"
#include "qwen4_topk_merge.hpp"
#include "argmax_geometry.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "qwen4_i8_tiers.hpp"
#include "qwen4_lora.hpp"
#include "qwen4_adaptive_k.hpp"
#include "platform.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <mutex>
#include <thread>

namespace xe2 {

namespace {

// Fail-closed 0/1 switch: unset -> dflt, "0" / "1" -> that value, anything else throws.
bool env_switch(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (!e) return dflt;
    const std::string v(e);
    if (v != "0" && v != "1") throw std::runtime_error(std::string(name) + " must be 0 or 1 (got '" + v + "')");
    return v == "1";
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// In-place 128-point orthonormal Sylvester FWHT on CPU float[128]
void fwht128_cpu(float* a) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    const float inv = 0.08838834764831845f; // 1/sqrt(128)
    for (int i = 0; i < 128; ++i) a[i] *= inv;
}

void* upload_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems,
                  SafetensorsStore::H2DStream* stream = nullptr) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 2) {
        throw std::runtime_error("Fail-closed shape/size mismatch for " + name);
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (stream) stream->upload(st, tv, dev);
    else st.h2d_from_tensor(l0, tv, dev);
    return dev;
}

void* upload_bf16_folded_had128(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, int N, int K) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16" || tv.nbytes != (size_t)N * K * 2) {
        throw std::runtime_error("Fail-closed shape/dtype mismatch for folded Had128 " + name);
    }
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
    std::vector<uint16_t> dst((size_t)N * K);
    float tmp[128];
    for (int n = 0; n < N; ++n) {
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int j = 0; j < 128; ++j) tmp[j] = bf16_to_f32_host(src[(size_t)n * K + k0 + j]);
            fwht128_cpu(tmp);
            for (int j = 0; j < 128; ++j) dst[(size_t)n * K + k0 + j] = f32_to_bf16_rn(tmp[j]);
        }
    }
    void* dev = l0.alloc_device(dst.size() * 2, 64);
    l0.h2d(dev, dst.data(), dst.size() * 2);
    l0.sync();
    return dev;
}

void* upload_as_f32(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed elem count mismatch for " + name);
    }
    std::vector<float> tmp(expected_elems);
    if (tv.dtype == "F32") {
        std::memcpy(tmp.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed unsupported dtype for " + name + ": " + tv.dtype);
    }
    void* dev = l0.alloc_device(expected_elems * sizeof(float), 64);
    l0.h2d(dev, tmp.data(), expected_elems * sizeof(float));
    l0.sync();
    return dev;
}

void* upload_fused_bf16_rows(L0Runtime& l0, const SafetensorsStore& st,
                             const std::vector<std::string>& names, int K, int expected_N,
                             SafetensorsStore::H2DStream* stream = nullptr) {
    int n_total = 0;
    for (const auto& nm : names) {
        const auto& tv = st.get(nm);
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != K) {
            throw std::runtime_error("Fail-closed fused BF16 shape/dtype mismatch: " + nm);
        }
        n_total += (int)tv.shape[0];
    }
    if (n_total != expected_N) {
        throw std::runtime_error("Fail-closed fused BF16 total N mismatch");
    }

    void* dev = l0.alloc_device((size_t)expected_N * K * 2, 64);
    SafetensorsStore::H2DStream local_stream(l0);
    SafetensorsStore::H2DStream& up = stream ? *stream : local_stream;
    int n_off = 0;
    for (const auto& nm : names) {
        const auto& tv = st.get(nm);
        up.upload(st, tv, static_cast<uint8_t*>(dev) + (size_t)n_off * K * 2);
        n_off += (int)tv.shape[0];
    }
    l0.sync();
    return dev;
}

// W8A16 INT8 tier loaders: defined with the other sliced loaders below (after ColSliceSpec).
Q4Linear load_i8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::vector<std::string>& prefixes,
                        int expected_K, int expected_N, const i8tiers::I8TierTable& i8);
Q4MoE load_i8_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8);

// Loads a single or vertically-fused linear (auto-detects BF16 vs XeBit4 vs XeBit3 vs W8A16 INT8, fail-closed!)
// A fused group either ships .i8_weight for every part or for none of them.
Q4Linear load_q4_linear(L0Runtime& l0, const SafetensorsStore& st,
                        const std::vector<std::string>& prefixes, int expected_K, int expected_N,
                        const i8tiers::I8TierTable& i8, SafetensorsStore::H2DStream* stream = nullptr) {
    Q4Linear lin;
    lin.K = expected_K;
    lin.N = expected_N;

    int n_i8 = 0;
    for (const auto& p : prefixes) n_i8 += st.has(p + ".i8_weight") ? 1 : 0;
    if (n_i8 > 0) {
        if (n_i8 != (int)prefixes.size()) {
            throw std::runtime_error("Fail-closed: fused projection group mixes .i8_weight with another storage at " + prefixes[0]);
        }
        return load_i8_linear(l0, st, prefixes, expected_K, expected_N, i8);
    }

    bool has_packed = st.has(prefixes[0] + ".q_pack");
    bool has_bf16   = st.has(prefixes[0] + ".weight");
    if (!has_packed && !has_bf16) {
        throw std::runtime_error("Fail-closed: missing both .q_pack and .weight for " + prefixes[0]);
    }
    if (!has_packed) {
        lin.bits = 16;
        std::vector<std::string> wnames;
        for (const auto& p : prefixes) wnames.push_back(p + ".weight");
        lin.bf16_w = upload_fused_bf16_rows(l0, st, wnames, expected_K, expected_N, stream);
        return lin;
    }

    const auto& q0 = st.get(prefixes[0] + ".q_pack");
    if (q0.dtype != "I32" || q0.shape.size() != 2) {
        throw std::runtime_error("Fail-closed q_pack dtype/rank for " + prefixes[0]);
    }
    int64_t r0 = q0.shape[0];
    int bits = 0;
    if (r0 == expected_K / 8) bits = 4;
    else if (r0 == 3 * (expected_K / 32)) bits = 3;
    else throw std::runtime_error("Fail-closed unknown q_pack row count for " + prefixes[0]);
    lin.bits = bits;

    int q_rows = (int)r0;
    int u_rows = expected_K / 64;

    if (prefixes.size() == 1) {
        const auto& tvq = st.get(prefixes[0] + ".q_pack");
        const auto& tvu = st.get(prefixes[0] + ".u_pack");
        const auto& tvd = st.get(prefixes[0] + ".d_row");
        if (tvq.shape[1] != expected_N || tvq.nbytes != (size_t)q_rows * expected_N * 4 ||
            tvu.shape.size() != 2 || tvu.shape[0] != u_rows || tvu.shape[1] != expected_N ||
            tvu.nbytes != (size_t)u_rows * expected_N * 2 ||
            tvd.dtype != "F32" || tvd.shape.size() != 1 || tvd.shape[0] != expected_N ||
            tvd.nbytes != (size_t)expected_N * 4) {
            throw std::runtime_error("Fail-closed packed tensor mismatch for " + prefixes[0]);
        }
        const bool has_bc = st.has(prefixes[0] + ".bias_corr");
        const TensorView* bc = nullptr;
        if (has_bc) {
            bc = &st.get(prefixes[0] + ".bias_corr");
            if (bc->dtype != "F32" || bc->shape.size() != 1 || bc->shape[0] != expected_N ||
                bc->nbytes != (size_t)expected_N * 4) {
                throw std::runtime_error("Fail-closed bias_corr shape/dtype mismatch for " + prefixes[0]);
            }
        }
        lin.q_pack = l0.alloc_device(tvq.nbytes, 64);
        lin.u_pack = l0.alloc_device(tvu.nbytes, 64);
        lin.d_row  = l0.alloc_device(tvd.nbytes, 64);
        if (has_bc) lin.bias_corr = l0.alloc_device(bc->nbytes, 64);
        SafetensorsStore::H2DStream local_stream(l0);
        SafetensorsStore::H2DStream& up = stream ? *stream : local_stream;
        up.upload(st, tvq, lin.q_pack);
        up.upload(st, tvu, lin.u_pack);
        up.upload(st, tvd, lin.d_row);
        if (has_bc) up.upload(st, *bc, lin.bias_corr);
        l0.sync();
        return lin;
    }

    std::vector<int32_t> q_all((size_t)q_rows * expected_N);
    std::vector<uint16_t> u_all((size_t)u_rows * expected_N);
    std::vector<float> d_all((size_t)expected_N);
    bool any_bc = false;
    for (const auto& p : prefixes) {
        if (st.has(p + ".bias_corr")) any_bc = true;
    }
    std::vector<float> bc_all(any_bc ? (size_t)expected_N : 0, 0.0f);

    int n_off = 0;
    for (const auto& p : prefixes) {
        const auto& tvq = st.get(p + ".q_pack");
        const auto& tvu = st.get(p + ".u_pack");
        const auto& tvd = st.get(p + ".d_row");
        if (tvq.shape[0] != q_rows || tvu.shape[0] != u_rows || tvd.shape[0] != tvq.shape[1]) {
            throw std::runtime_error("Fail-closed packed tensor mismatch for " + p);
        }
        int rn = (int)tvq.shape[1];
        const int32_t* sq = reinterpret_cast<const int32_t*>(tvq.data);
        const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_all.data() + (size_t)r * expected_N + n_off, sq + (size_t)r * rn, (size_t)rn * 4);
        }
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_all.data() + (size_t)r * expected_N + n_off, su + (size_t)r * rn, (size_t)rn * 2);
        }
        std::memcpy(d_all.data() + n_off, tvd.data, (size_t)rn * 4);
        if (st.has(p + ".bias_corr")) {
            const auto& tvb = st.get(p + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != rn) {
                throw std::runtime_error("Fail-closed bias_corr shape/dtype mismatch for " + p);
            }
            std::memcpy(bc_all.data() + n_off, tvb.data, (size_t)rn * 4);
        }
        n_off += rn;
    }
    if (n_off != expected_N) {
        throw std::runtime_error("Fail-closed fused packed linear N mismatch on " + prefixes[0]);
    }
    lin.q_pack = l0.alloc_device(q_all.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_all.size() * 2, 64);
    lin.d_row  = l0.alloc_device(d_all.size() * 4, 64);
    if (any_bc) lin.bias_corr = l0.alloc_device(bc_all.size() * 4, 64);
    l0.h2d(lin.q_pack, q_all.data(), q_all.size() * 4);
    l0.h2d(lin.u_pack, u_all.data(), u_all.size() * 2);
    l0.h2d(lin.d_row,  d_all.data(), d_all.size() * 4);
    if (any_bc) l0.h2d(lin.bias_corr, bc_all.data(), bc_all.size() * 4);
    l0.sync();
    return lin;
}

// Shape/dtype validation of a packed routed-expert tensor group; no upload. Sets bits, E, K, N only.
static Q4MoE q4_moe_meta(const SafetensorsStore& st, const std::string& prefix, int E, int K, int N) {
    Q4MoE m;
    m.E = E; m.K = K; m.N = N;
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    if (tvq.dtype != "I32" || tvq.shape.size() != 3 || tvq.shape[0] != E || tvq.shape[2] != N) {
        throw std::runtime_error("Fail-closed MoE q_pack shape/dtype for " + prefix);
    }
    if (tvq.shape[1] == K / 8) m.bits = 4;
    else if (tvq.shape[1] == 3 * (K / 32)) m.bits = 3;
    else throw std::runtime_error("Fail-closed MoE q_pack rows for " + prefix);
    if (tvu.shape.size() != 3 || tvu.shape[0] != E || tvu.shape[1] != K / 64 || tvu.shape[2] != N) {
        throw std::runtime_error("Fail-closed MoE u_pack shape for " + prefix);
    }
    if (tvd.dtype != "F32" || tvd.shape.size() != 2 || tvd.shape[0] != E || tvd.shape[1] != N) {
        throw std::runtime_error("Fail-closed MoE d_row shape for " + prefix);
    }
    if (st.has(prefix + ".bias_corr")) {
        const auto& tvb = st.get(prefix + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != N) {
            throw std::runtime_error("Fail-closed MoE bias_corr shape/dtype for " + prefix);
        }
    }
    return m;
}

// --moe-cache-slots: metadata only. An INT8 routed-expert tier is refused (its kernels are not wired to slot ids).
static Q4MoE peek_q4_moe_for_cache(const SafetensorsStore& st, const std::string& prefix, int E, int K, int N) {
    if (st.has(prefix + ".i8_weight")) {
        throw std::runtime_error("Fail-closed: --moe-cache-slots does not support INT8 routed experts (" + prefix +
                                 ".i8_weight); verified formats are XeBit3 (3b/3b), XeBit4.3 (3b/4b) and XeBit4.9 (4b/4b)");
    }
    return q4_moe_meta(st, prefix, E, K, N);
}

// Resident routed experts use the same bounded-RAM streaming uploader as the dense weight path.
using MoeLoadStage = SafetensorsStore::H2DStream;

Q4MoE load_q4_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8, MoeLoadStage* load_stage = nullptr) {
    if (st.has(prefix + ".i8_weight")) return load_i8_moe(l0, st, prefix, E, K, N, i8);
    Q4MoE m = q4_moe_meta(st, prefix, E, K, N);
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    m.q_pack = l0.alloc_device(tvq.nbytes, 64);
    m.u_pack = l0.alloc_device(tvu.nbytes, 64);
    m.d_row  = l0.alloc_device(tvd.nbytes, 64);
    if (load_stage) {
        load_stage->upload(st, tvq, m.q_pack);
        load_stage->upload(st, tvu, m.u_pack);
        load_stage->upload(st, tvd, m.d_row);
    } else {
        l0.h2d(m.q_pack, tvq.data, tvq.nbytes);
        l0.h2d(m.u_pack, tvu.data, tvu.nbytes);
        l0.h2d(m.d_row,  tvd.data, tvd.nbytes);
    }
    if (st.has(prefix + ".bias_corr")) {
        const auto& tvb = st.get(prefix + ".bias_corr");
        m.bias_corr = l0.alloc_device(tvb.nbytes, 64);
        if (load_stage) load_stage->upload(st, tvb, m.bias_corr);
        else l0.h2d(m.bias_corr, tvb.data, tvb.nbytes);
    }
    l0.sync();
    return m;
}

static void quantize_bf16_to_int8_rows(const uint16_t* src, int N, int K,
                                       std::vector<int8_t>& out_q, std::vector<float>& out_sc) {
    out_q.resize((size_t)N * K);
    out_sc.resize((size_t)N);
    int nthr = std::min(8, std::max(1, N / 64));
    std::vector<std::thread> threads;
    threads.reserve(nthr);
    for (int t = 0; t < nthr; ++t) {
        int r0 = (int)((int64_t)t * N / nthr);
        int r1 = (int)((int64_t)(t + 1) * N / nthr);
        threads.emplace_back([&, r0, r1]() {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                float amax = 0.0f;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)row[k] << 16;
                    float v; std::memcpy(&v, &u, 4);
                    float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float sc = std::max(amax, 1e-12f) / 127.0f;
                float inv = 1.0f / sc;
                out_sc[r] = sc;
                int8_t* dst = out_q.data() + (size_t)r * K;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)row[k] << 16;
                    float v; std::memcpy(&v, &u, 4);
                    int q = (int)std::lrintf(v * inv);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    dst[k] = (int8_t)q;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

static Q4Linear load_bf16_as_int8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::string& key, int K, int N) {
    const auto& tv = st.get(key);
    if (tv.dtype != "BF16" || tv.nbytes != (size_t)N * K * 2) {
        throw std::runtime_error("Fail-closed BF16->INT8 shape/dtype mismatch for " + key);
    }
    return upload_bf16_rows_as_int8_vnni(l0, reinterpret_cast<const uint16_t*>(tv.data), N, K);
}


struct ColSliceSpec {
    std::string prefix;
    int col_start;
    int col_len;
};

// ===========================================================================
// W8A16 INT8 tier tensors (XeBit4.9 / 5.5 / 6.2 / 8.3). src/qwen4_i8_tiers.hpp owns the contract:
// every INT8 loader resolves the module's tier from config.json (I8TierTable::resolve throws when it is
// not declared), checks the full tensor against that declaration and the geometry the engine drives it
// with, and refuses a module that ships a second storage or a bias_corr next to its i8_weight.
// Device layout == checkpoint layout: q_pack = I8 rows, d_row = FP32 scales (both sliced, never repacked).
// ===========================================================================
i8tiers::TensorInfo i8_tensor_info(const TensorView& tv) {
    return i8tiers::TensorInfo{tv.dtype, tv.shape, tv.nbytes};
}

void i8_reject_sidecars(const SafetensorsStore& st, const std::string& p) {
    for (const char* leaf : {".weight", ".q_pack", ".u_pack", ".d_row", ".bias_corr"}) {
        if (st.has(p + leaf)) {
            throw std::runtime_error("Fail-closed: " + p + ".i8_weight conflicts with " + p + leaf +
                                     " (a W8A16 INT8 module ships .i8_weight + .i8_scale only)");
        }
    }
}

// Validates <p>.i8_weight / .i8_scale against config.json and (E, K, N); returns both tensors.
std::pair<const TensorView*, const TensorView*> i8_checked(const SafetensorsStore& st, const std::string& p,
                                                            const i8tiers::I8TierTable& i8, bool is_moe,
                                                            int E, int K, int N) {
    if (!st.has(p + ".i8_scale")) throw std::runtime_error("Fail-closed: " + p + " ships .i8_weight but no .i8_scale");
    const TensorView& tw = st.get(p + ".i8_weight");
    const TensorView& ts = st.get(p + ".i8_scale");
    const std::string err = i8tiers::i8_validate_module(i8.resolve(p), i8_tensor_info(tw), i8_tensor_info(ts),
                                                        is_moe, E, K, N);
    if (!err.empty()) throw std::runtime_error("Fail-closed INT8 tensor " + p + ": " + err);
    return {&tw, &ts};
}

// The fused loaders learn each part's N from its own header; K must match the geometry up front.
int i8_part_rows(const TensorView& tw, const std::string& p, int K) {
    if (tw.shape.size() != 2 || tw.shape[1] != K) {
        throw std::runtime_error("Fail-closed INT8 tensor " + p + ": i8_weight must be [N, " + std::to_string(K) +
                                 "] (got " + i8tiers::i8_shape_str(tw.shape) + ")");
    }
    return (int)tw.shape[0];
}

void i8_same_tier(const i8tiers::I8TierTable& i8, const i8tiers::Meta& meta, const std::string& p) {
    if (!meta.same(i8.resolve(p))) {
        throw std::runtime_error("Fail-closed: mismatched INT8 tiers inside one fused projection group at " + p);
    }
}

// Uploads a host-staged shard and returns only once both copies completed, so the caller's vectors can go.
Q4Linear i8_upload_linear(L0Runtime& l0, const int8_t* w, size_t w_bytes, const float* s, size_t s_bytes,
                          const i8tiers::Meta& meta, int K, int N) {
    (void)w_bytes;
    Q4Linear lin;
    lin.bits = 8;
    lin.group_size = meta.group_size;
    lin.had_block = meta.had_block;
    lin.K = K;
    lin.N = N;
    auto qv = i8tiers::i8_pack_vnni(w, N, K);
    lin.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    lin.d_row  = l0.alloc_device(s_bytes, 64);
    l0.h2d(lin.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(lin.d_row,  s, s_bytes);
    l0.sync();
    return lin;
}

void i8_upload_moe(L0Runtime& l0, Q4MoE& m, const int8_t* w, size_t w_bytes, const float* s, size_t s_bytes) {
    (void)w_bytes;
    if ((m.N & 15) != 0 || (m.K & 31) != 0) {
        throw std::runtime_error("i8_upload_moe VNNI repack requires N%16==0 and K%32==0");
    }
    const size_t nb_tot = (size_t)(m.N >> 4);
    const size_t kb_tot = (size_t)(m.K >> 5);
    const size_t exp_u32 = nb_tot * kb_tot * 128u;
    std::vector<uint32_t> qv((size_t)m.E * exp_u32);
    for (int e = 0; e < m.E; ++e) {
        const int8_t* src = w + (size_t)e * m.N * m.K;
        uint32_t* dst_e = qv.data() + (size_t)e * exp_u32;
        for (size_t nb = 0; nb < nb_tot; ++nb) {
            for (size_t kb = 0; kb < kb_tot; ++kb) {
                uint32_t* out = dst_e + (nb * kb_tot + kb) * 128u;
                for (int c = 0; c < 16; ++c) {
                    const uint32_t* row = reinterpret_cast<const uint32_t*>(src + (nb * 16u + (size_t)c) * (size_t)m.K + kb * 32u);
                    for (int r = 0; r < 8; ++r) {
                        out[r * 16 + c] = row[r];
                    }
                }
            }
        }
    }
    m.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    m.d_row  = l0.alloc_device(s_bytes, 64);
    l0.h2d(m.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(m.d_row,  s, s_bytes);
    l0.sync(); // Keep the caller's staging vectors alive until both async DMA uploads finish.
}

// Whole (TP = 1) linear, or a vertical concat of whole parts (in_proj_qkv | in_proj_z, gate | up, ...).
Q4Linear load_i8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::vector<std::string>& prefixes,
                        int expected_K, int expected_N, const i8tiers::I8TierTable& i8) {
    i8tiers::Meta meta;
    std::vector<const TensorView*> ws(prefixes.size(), nullptr), ss(prefixes.size(), nullptr);
    std::vector<int> ns(prefixes.size(), 0);
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const std::string& p = prefixes[i];
        i8_reject_sidecars(st, p);
        const i8tiers::Meta m = i8.resolve(p);
        if (i == 0) meta = m;
        else i8_same_tier(i8, meta, p);
        const TensorView& tw = st.get(p + ".i8_weight");
        ns[i] = i8_part_rows(tw, p, expected_K);
        const auto tvs = i8_checked(st, p, i8, /*is_moe=*/false, 0, expected_K, ns[i]);
        ws[i] = tvs.first;
        ss[i] = tvs.second;
    }
    int n_tot = 0;
    for (int n : ns) n_tot += n;
    if (n_tot != expected_N) throw std::runtime_error("Fail-closed fused INT8 linear N mismatch on " + prefixes[0]);
    const int sw = i8tiers::i8_is_g128(meta) ? expected_K / i8tiers::kGroup : 1; // scale entries per row
    std::vector<int8_t> w_all((size_t)expected_N * expected_K);
    std::vector<float>  s_all((size_t)expected_N * sw);
    int n_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
        i8tiers::i8_copy_rows(reinterpret_cast<const int8_t*>(ws[i]->data), ns[i], expected_K, 0, ns[i],
                              w_all.data() + (size_t)n_off * expected_K);
        i8tiers::i8_copy_rows(reinterpret_cast<const float*>(ss[i]->data), ns[i], sw, 0, ns[i],
                              s_all.data() + (size_t)n_off * sw);
        n_off += ns[i];
    }
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, expected_K, expected_N);
}

// Column-parallel shard (output rows) of one linear, or of several parts / sub-slices concatenated.
// Weight rows and scale rows share the leading N axis, so one row range serves both.
Q4Linear load_i8_linear_col_slices(L0Runtime& l0, const SafetensorsStore& st,
                                   const std::vector<ColSliceSpec>& specs, int expected_K,
                                   const i8tiers::I8TierTable& i8) {
    i8tiers::Meta meta;
    std::vector<const TensorView*> ws(specs.size(), nullptr), ss(specs.size(), nullptr);
    std::vector<int> fulls(specs.size(), 0);
    int total_N = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const ColSliceSpec& sp = specs[i];
        i8_reject_sidecars(st, sp.prefix);
        const i8tiers::Meta m = i8.resolve(sp.prefix);
        if (i == 0) meta = m;
        else i8_same_tier(i8, meta, sp.prefix);
        fulls[i] = i8_part_rows(st.get(sp.prefix + ".i8_weight"), sp.prefix, expected_K);
        const auto tvs = i8_checked(st, sp.prefix, i8, /*is_moe=*/false, 0, expected_K, fulls[i]);
        ws[i] = tvs.first;
        ss[i] = tvs.second;
        total_N += sp.col_len;
    }
    const int sw = i8tiers::i8_is_g128(meta) ? expected_K / i8tiers::kGroup : 1;
    std::vector<int8_t> w_all((size_t)total_N * expected_K);
    std::vector<float>  s_all((size_t)total_N * sw);
    int n_off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const ColSliceSpec& sp = specs[i];
        if (sp.col_start < 0 || sp.col_len <= 0 || sp.col_start + sp.col_len > fulls[i]) {
            throw std::runtime_error("Fail-closed INT8 col-slice out of bounds: " + sp.prefix);
        }
        i8tiers::i8_copy_rows(reinterpret_cast<const int8_t*>(ws[i]->data), fulls[i], expected_K, sp.col_start, sp.col_len,
                              w_all.data() + (size_t)n_off * expected_K);
        i8tiers::i8_copy_rows(reinterpret_cast<const float*>(ss[i]->data), fulls[i], sw, sp.col_start, sp.col_len,
                              s_all.data() + (size_t)n_off * sw);
        n_off += sp.col_len;
    }
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, expected_K, total_N);
}

// Row-parallel shard (K range [k_start, +k_len), 128-aligned) of one linear: weight columns and, for
// int8_g128, the matching scale columns. int8_had128 keeps its single per-row scale untouched because
// the FWHT-128 blocks are K-independent (the caller offsets `signs` by k_start).
Q4Linear load_i8_linear_row_slice(L0Runtime& l0, const SafetensorsStore& st, const std::string& p,
                                  int full_K, int k_start, int k_len, int expected_N,
                                  const i8tiers::I8TierTable& i8) {
    i8_reject_sidecars(st, p);
    const auto tvs = i8_checked(st, p, i8, /*is_moe=*/false, 0, full_K, expected_N);
    const i8tiers::Meta meta = i8.resolve(p);
    const int8_t* w = reinterpret_cast<const int8_t*>(tvs.first->data);
    const float*  s = reinterpret_cast<const float*>(tvs.second->data);
    const int sw = i8tiers::i8_is_g128(meta) ? k_len / i8tiers::kGroup : 1;
    std::vector<int8_t> w_all((size_t)expected_N * k_len);
    std::vector<float>  s_all((size_t)expected_N * sw);
    i8tiers::i8_copy_k_slice_i8(w, expected_N, full_K, k_start, k_len, w_all.data());
    if (i8tiers::i8_is_g128(meta)) i8tiers::i8_copy_k_slice_scale(s, expected_N, full_K, k_start, k_len, s_all.data());
    else                           std::memcpy(s_all.data(), s, (size_t)expected_N * sizeof(float));
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, k_len, expected_N);
}

Q4MoE load_i8_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8) {
    i8_reject_sidecars(st, prefix);
    const auto tvs = i8_checked(st, prefix, i8, /*is_moe=*/true, E, K, N);
    const i8tiers::Meta meta = i8.resolve(prefix);
    Q4MoE m;
    m.bits = 8;
    m.group_size = meta.group_size;
    m.had_block = meta.had_block;
    m.E = E;
    m.K = K;
    m.N = N;
    i8_upload_moe(l0, m, reinterpret_cast<const int8_t*>(tvs.first->data), tvs.first->nbytes,
                  reinterpret_cast<const float*>(tvs.second->data), tvs.second->nbytes);
    return m;
}

// TP shard of the routed experts, the same geometry as load_q4_moe_tp:
//   is_gate_up: gate[r*I_loc .. +I_loc] | up[I_full + r*I_loc .. +I_loc] along N -> N_local = 2*I_loc
//   down:       K range [r*k_loc, +k_loc) (128-aligned, so whole groups) -> K_local = k_loc
Q4MoE load_i8_moe_tp(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix,
                     int E, int full_K, int full_N, int tp_rank, int tp_size, bool is_gate_up,
                     const i8tiers::I8TierTable& i8) {
    if (tp_size == 1) return load_i8_moe(l0, st, prefix, E, full_K, full_N, i8);
    i8_reject_sidecars(st, prefix);
    const auto tvs = i8_checked(st, prefix, i8, /*is_moe=*/true, E, full_K, full_N);
    const i8tiers::Meta meta = i8.resolve(prefix);
    const int G = full_K / i8tiers::kGroup;
    const int8_t* w = reinterpret_cast<const int8_t*>(tvs.first->data);
    const float*  s = reinterpret_cast<const float*>(tvs.second->data);

    Q4MoE m;
    m.bits = 8;
    m.group_size = meta.group_size;
    m.had_block = meta.had_block;
    m.E = E;
    if (is_gate_up) {
        const int I_full = full_N / 2;
        const int I_loc  = i8tiers::i8_shard_len(I_full, tp_size);
        const int n_loc  = 2 * I_loc;
        m.K = full_K;
        m.N = n_loc;
        std::vector<int8_t> wo((size_t)E * n_loc * full_K);
        std::vector<float>  so((size_t)E * n_loc * G);
        for (int e = 0; e < E; ++e) {
            i8tiers::i8_copy_gate_up_rows(w + (size_t)e * full_N * full_K, full_N, I_full, I_loc, tp_rank, full_K,
                                          wo.data() + (size_t)e * n_loc * full_K);
            i8tiers::i8_copy_gate_up_rows(s + (size_t)e * full_N * G, full_N, I_full, I_loc, tp_rank, G,
                                          so.data() + (size_t)e * n_loc * G);
        }
        i8_upload_moe(l0, m, wo.data(), wo.size(), so.data(), so.size() * sizeof(float));
    } else {
        const int k_loc = i8tiers::i8_shard_len(full_K, tp_size);
        const int k0    = tp_rank * k_loc;
        const int gl    = k_loc / i8tiers::kGroup;
        m.K = k_loc;
        m.N = full_N;
        std::vector<int8_t> wo((size_t)E * full_N * k_loc);
        std::vector<float>  so((size_t)E * full_N * gl);
        for (int e = 0; e < E; ++e) {
            i8tiers::i8_copy_k_slice_i8(w + (size_t)e * full_N * full_K, full_N, full_K, k0, k_loc,
                                        wo.data() + (size_t)e * full_N * k_loc);
            i8tiers::i8_copy_k_slice_scale(s + (size_t)e * full_N * G, full_N, full_K, k0, k_loc,
                                           so.data() + (size_t)e * full_N * gl);
        }
        i8_upload_moe(l0, m, wo.data(), wo.size(), so.data(), so.size() * sizeof(float));
    }
    return m;
}

// Column-parallel sliced loader (supports BF16, XeBit4, XeBit3, W8A16 INT8, arbitrary concatenated sub-slices!)
Q4Linear load_q4_linear_col_slices(L0Runtime& l0, const SafetensorsStore& st,
                                   const std::vector<ColSliceSpec>& specs, int expected_K,
                                   const i8tiers::I8TierTable& i8) {
    int total_N = 0;
    for (const auto& sp : specs) total_N += sp.col_len;
    Q4Linear lin;
    lin.K = expected_K;
    lin.N = total_N;

    int n_i8 = 0;
    for (const auto& sp : specs) n_i8 += st.has(sp.prefix + ".i8_weight") ? 1 : 0;
    if (n_i8 > 0) {
        if (n_i8 != (int)specs.size()) {
            throw std::runtime_error("Fail-closed: fused column-slice group mixes .i8_weight with another storage at " + specs[0].prefix);
        }
        return load_i8_linear_col_slices(l0, st, specs, expected_K, i8);
    }

    bool has_packed = st.has(specs[0].prefix + ".q_pack");
    if (!has_packed) {
        lin.bits = 16;
        std::vector<uint16_t> buf((size_t)total_N * expected_K);
        int n_off = 0;
        for (const auto& sp : specs) {
            const auto& tv = st.get(sp.prefix + ".weight");
            if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != expected_K)
                throw std::runtime_error("Fail-closed BF16 col-slice mismatch: " + sp.prefix);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
            std::memcpy(buf.data() + (size_t)n_off * expected_K,
                        src + (size_t)sp.col_start * expected_K,
                        (size_t)sp.col_len * expected_K * 2);
            n_off += sp.col_len;
        }
        lin.bf16_w = l0.alloc_device(buf.size() * 2, 64);
        l0.h2d(lin.bf16_w, buf.data(), buf.size() * 2);
        l0.sync();
        return lin;
    }

    const auto& q0 = st.get(specs[0].prefix + ".q_pack");
    int q_rows = (int)q0.shape[0];
    int u_rows = expected_K / 64;
    if (q_rows == expected_K / 8) lin.bits = 4;
    else if (q_rows == 3 * (expected_K / 32)) lin.bits = 3;
    else throw std::runtime_error("Fail-closed unknown q_pack rows for " + specs[0].prefix);

    std::vector<int32_t>  q_all((size_t)q_rows * total_N);
    std::vector<uint16_t> u_all((size_t)u_rows * total_N);
    std::vector<float>    d_all((size_t)total_N);
    bool any_bc = false;
    for (const auto& sp : specs) {
        if (st.has(sp.prefix + ".bias_corr")) any_bc = true;
    }
    std::vector<float> bc_all(any_bc ? (size_t)total_N : 0, 0.0f);

    int n_off = 0;
    for (const auto& sp : specs) {
        const auto& tvq = st.get(sp.prefix + ".q_pack");
        const auto& tvu = st.get(sp.prefix + ".u_pack");
        const auto& tvd = st.get(sp.prefix + ".d_row");
        int full_N = (int)tvq.shape[1];
        if (sp.col_start < 0 || sp.col_start + sp.col_len > full_N)
            throw std::runtime_error("Fail-closed col-slice out of bounds: " + sp.prefix);
        const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data);
        const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
        const float*    sd = reinterpret_cast<const float*>(tvd.data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_all.data() + (size_t)r * total_N + n_off,
                        sq + (size_t)r * full_N + sp.col_start, (size_t)sp.col_len * 4);
        }
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_all.data() + (size_t)r * total_N + n_off,
                        su + (size_t)r * full_N + sp.col_start, (size_t)sp.col_len * 2);
        }
        std::memcpy(d_all.data() + n_off, sd + sp.col_start, (size_t)sp.col_len * 4);
        if (st.has(sp.prefix + ".bias_corr")) {
            const auto& tvb = st.get(sp.prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != full_N) {
                throw std::runtime_error("Fail-closed col-slice bias_corr shape/dtype: " + sp.prefix);
            }
            const float* sb = reinterpret_cast<const float*>(tvb.data);
            std::memcpy(bc_all.data() + n_off, sb + sp.col_start, (size_t)sp.col_len * 4);
        }
        n_off += sp.col_len;
    }
    lin.q_pack = l0.alloc_device(q_all.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_all.size() * 2, 64);
    lin.d_row  = l0.alloc_device(d_all.size() * 4, 64);
    if (any_bc) lin.bias_corr = l0.alloc_device(bc_all.size() * 4, 64);
    l0.h2d(lin.q_pack, q_all.data(), q_all.size() * 4);
    l0.h2d(lin.u_pack, u_all.data(), u_all.size() * 2);
    l0.h2d(lin.d_row,  d_all.data(), d_all.size() * 4);
    if (any_bc) l0.h2d(lin.bias_corr, bc_all.data(), bc_all.size() * 4);
    l0.sync();
    return lin;
}

// Row-parallel sliced loader (slices K at 128-element Had128 boundaries!)
Q4Linear load_q4_linear_row_slice(L0Runtime& l0, const SafetensorsStore& st,
                                  const std::string& prefix, int full_K, int k_start, int k_len, int expected_N,
                                  const i8tiers::I8TierTable& i8) {
    if ((k_start % 128) != 0 || (k_len % 128) != 0 || k_start + k_len > full_K)
        throw std::runtime_error("Fail-closed row-slice K not 128-aligned: " + prefix);
    Q4Linear lin;
    lin.K = k_len;
    lin.N = expected_N;
    if (st.has(prefix + ".i8_weight")) {
        return load_i8_linear_row_slice(l0, st, prefix, full_K, k_start, k_len, expected_N, i8);
    }
    if (!st.has(prefix + ".q_pack")) {
        lin.bits = 16;
        const auto& tv = st.get(prefix + ".weight");
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        std::vector<uint16_t> buf((size_t)expected_N * k_len);
        for (int n = 0; n < expected_N; ++n) {
            std::memcpy(buf.data() + (size_t)n * k_len, src + (size_t)n * full_K + k_start, (size_t)k_len * 2);
        }
        lin.bf16_w = l0.alloc_device(buf.size() * 2, 64);
        l0.h2d(lin.bf16_w, buf.data(), buf.size() * 2);
        l0.sync();
        return lin;
    }
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    int full_q_rows = (int)tvq.shape[0];
    int q_r0 = 0, q_rlen = 0;
    if (full_q_rows == full_K / 8) { lin.bits = 4; q_r0 = k_start / 8; q_rlen = k_len / 8; }
    else if (full_q_rows == 3 * (full_K / 32)) { lin.bits = 3; q_r0 = 3 * (k_start / 32); q_rlen = 3 * (k_len / 32); }
    else throw std::runtime_error("Fail-closed unknown q_pack rows for row-slice " + prefix);
    int u_r0 = k_start / 64, u_rlen = k_len / 64;

    const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data) + (size_t)q_r0 * expected_N;
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data) + (size_t)u_r0 * expected_N;
    size_t q_bytes = (size_t)q_rlen * expected_N * 4;
    size_t u_bytes = (size_t)u_rlen * expected_N * 2;
    lin.q_pack = l0.alloc_device(q_bytes, 64);
    lin.u_pack = l0.alloc_device(u_bytes, 64);
    lin.d_row  = l0.alloc_device(tvd.nbytes, 64);
    l0.h2d(lin.q_pack, sq, q_bytes);
    l0.h2d(lin.u_pack, su, u_bytes);
    l0.h2d(lin.d_row,  tvd.data, tvd.nbytes);
    if (st.has(prefix + ".bias_corr")) {
        const auto& tvb = st.get(prefix + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != expected_N) {
            throw std::runtime_error("Fail-closed row-slice bias_corr shape/dtype: " + prefix);
        }
        // Only the k_start==0 rank adds bias_corr so TP all-reduce sums it exactly once.
        if (k_start == 0) {
            lin.bias_corr = l0.alloc_device(tvb.nbytes, 64);
            l0.h2d(lin.bias_corr, tvb.data, tvb.nbytes);
        }
    }
    l0.sync();
    return lin;
}

// TP-MoE sliced loader:
//   is_gate_up=true:  slices gate[r*I_loc .. +I_loc] and up[I_full + r*I_loc .. +I_loc] along N -> N_local = 2*I_loc
//   is_gate_up=false: slices [r*I_loc .. +I_loc] along K (128-aligned!) -> K_local = I_loc
Q4MoE load_q4_moe_tp(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix,
                     int E, int full_K, int full_N, int tp_rank, int tp_size, bool is_gate_up,
                     const i8tiers::I8TierTable& i8, MoeLoadStage* load_stage = nullptr) {
    if (tp_size == 1) return load_q4_moe(l0, st, prefix, E, full_K, full_N, i8, load_stage);
    if (st.has(prefix + ".i8_weight")) {
        return load_i8_moe_tp(l0, st, prefix, E, full_K, full_N, tp_rank, tp_size, is_gate_up, i8);
    }
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    int full_q_rows = (int)tvq.shape[1];
    int full_u_rows = full_K / 64;
    int bits = (full_q_rows == full_K / 8) ? 4 : (full_q_rows == 3 * (full_K / 32) ? 3 : 0);
    if (bits == 0) throw std::runtime_error("Fail-closed MoE TP bits for " + prefix);

    const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
    const float*    sd = reinterpret_cast<const float*>(tvd.data);

    Q4MoE m;
    m.bits = bits; m.E = E;
    if (is_gate_up) {
        int I_full = full_N / 2;
        int I_loc  = I_full / tp_size;
        int n_loc  = 2 * I_loc;
        int g0 = tp_rank * I_loc;
        int u0 = I_full + tp_rank * I_loc;
        m.K = full_K; m.N = n_loc;
        std::vector<int32_t>  qo((size_t)E * full_q_rows * n_loc);
        std::vector<uint16_t> uo((size_t)E * full_u_rows * n_loc);
        std::vector<float>    do_((size_t)E * n_loc);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < full_q_rows; ++r) {
                const int32_t* sr = sq + ((size_t)e * full_q_rows + r) * full_N;
                int32_t*       dr = qo.data() + ((size_t)e * full_q_rows + r) * n_loc;
                std::memcpy(dr,         sr + g0, (size_t)I_loc * 4);
                std::memcpy(dr + I_loc, sr + u0, (size_t)I_loc * 4);
            }
            for (int r = 0; r < full_u_rows; ++r) {
                const uint16_t* sr = su + ((size_t)e * full_u_rows + r) * full_N;
                uint16_t*       dr = uo.data() + ((size_t)e * full_u_rows + r) * n_loc;
                std::memcpy(dr,         sr + g0, (size_t)I_loc * 2);
                std::memcpy(dr + I_loc, sr + u0, (size_t)I_loc * 2);
            }
            const float* sf = sd + (size_t)e * full_N;
            float*       df = do_.data() + (size_t)e * n_loc;
            std::memcpy(df,         sf + g0, (size_t)I_loc * 4);
            std::memcpy(df + I_loc, sf + u0, (size_t)I_loc * 4);
        }
        m.q_pack = l0.alloc_device(qo.size() * 4, 64);
        m.u_pack = l0.alloc_device(uo.size() * 2, 64);
        m.d_row  = l0.alloc_device(do_.size() * 4, 64);
        std::vector<float> bo_;
        if (st.has(prefix + ".bias_corr")) {
            const auto& tvb = st.get(prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != full_N) {
                throw std::runtime_error("Fail-closed TP MoE bias_corr shape/dtype: " + prefix);
            }
            const float* sb = reinterpret_cast<const float*>(tvb.data);
            bo_.resize((size_t)E * n_loc);
            for (int e = 0; e < E; ++e) {
                const float* sf = sb + (size_t)e * full_N;
                float* df = bo_.data() + (size_t)e * n_loc;
                std::memcpy(df,         sf + g0, (size_t)I_loc * 4);
                std::memcpy(df + I_loc, sf + u0, (size_t)I_loc * 4);
            }
            m.bias_corr = l0.alloc_device(bo_.size() * 4, 64);
        }
        l0.h2d(m.q_pack, qo.data(), qo.size() * 4);
        l0.h2d(m.u_pack, uo.data(), uo.size() * 2);
        l0.h2d(m.d_row,  do_.data(), do_.size() * 4);
        if (m.bias_corr) l0.h2d(m.bias_corr, bo_.data(), bo_.size() * 4);
        l0.sync(); // Keep qo, uo, do_, bo_ alive until async DMA uploads finish.
    } else {
        int k_loc  = full_K / tp_size;
        int k0     = tp_rank * k_loc;
        int q_r0   = (bits == 4) ? (k0 / 8) : (3 * (k0 / 32));
        int q_rlen = (bits == 4) ? (k_loc / 8) : (3 * (k_loc / 32));
        int u_r0   = k0 / 64, u_rlen = k_loc / 64;
        m.K = k_loc; m.N = full_N;
        std::vector<int32_t>  qo((size_t)E * q_rlen * full_N);
        std::vector<uint16_t> uo((size_t)E * u_rlen * full_N);
        for (int e = 0; e < E; ++e) {
            std::memcpy(qo.data() + (size_t)e * q_rlen * full_N,
                        sq + ((size_t)e * full_q_rows + q_r0) * full_N,
                        (size_t)q_rlen * full_N * 4);
            std::memcpy(uo.data() + (size_t)e * u_rlen * full_N,
                        su + ((size_t)e * full_u_rows + u_r0) * full_N,
                        (size_t)u_rlen * full_N * 2);
        }
        m.q_pack = l0.alloc_device(qo.size() * 4, 64);
        m.u_pack = l0.alloc_device(uo.size() * 2, 64);
        m.d_row  = l0.alloc_device(tvd.nbytes, 64);
        if (st.has(prefix + ".bias_corr")) {
            const auto& tvb = st.get(prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != full_N) {
                throw std::runtime_error("Fail-closed TP MoE down bias_corr shape/dtype: " + prefix);
            }
            if (tp_rank == 0) {
                m.bias_corr = l0.alloc_device(tvb.nbytes, 64);
                l0.h2d(m.bias_corr, tvb.data, tvb.nbytes);
            }
        }
        l0.h2d(m.q_pack, qo.data(), qo.size() * 4);
        l0.h2d(m.u_pack, uo.data(), uo.size() * 2);
        l0.h2d(m.d_row,  tvd.data, tvd.nbytes);
        l0.sync(); // Keep qo, uo alive until async DMA uploads finish.
    }
    return m;
}

void* upload_bf16_row_slices(L0Runtime& l0, const SafetensorsStore& st,
                             const std::vector<ColSliceSpec>& specs, int row_width) {
    int total_rows = 0;
    for (const auto& sp : specs) total_rows += sp.col_len;
    std::vector<uint16_t> buf((size_t)total_rows * row_width);
    int off = 0;
    for (const auto& sp : specs) {
        const auto& tv = st.get(sp.prefix);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        std::memcpy(buf.data() + (size_t)off * row_width,
                    src + (size_t)sp.col_start * row_width,
                    (size_t)sp.col_len * row_width * 2);
        off += sp.col_len;
    }
    void* dev = l0.alloc_device(buf.size() * 2, 64);
    l0.h2d(dev, buf.data(), buf.size() * 2);
    l0.sync();
    return dev;
}

void* upload_as_f32_slice(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, int start, int len) {
    const auto& tv = st.get(name);
    std::vector<float> tmp((size_t)len);
    if (tv.dtype == "F32") {
        std::memcpy(tmp.data(), reinterpret_cast<const float*>(tv.data) + start, (size_t)len * 4);
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + start;
        for (int i = 0; i < len; ++i) tmp[i] = bf16_to_f32_host(src[i]);
    }
    void* dev = l0.alloc_device((size_t)len * 4, 64);
    l0.h2d(dev, tmp.data(), (size_t)len * 4);
    l0.sync();
    return dev;
}

Q4Linear load_bf16_as_int8_linear_slice(L0Runtime& l0, const SafetensorsStore& st,
                                        const std::string& key, int K, int row_start, int row_len) {
    const auto& tv = st.get(key);
    if (tv.dtype != "BF16") throw std::runtime_error("Fail-closed BF16->INT8 slice dtype for " + key);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + (size_t)row_start * K;
    return upload_bf16_rows_as_int8_vnni(l0, src, row_len, K);
}

static Q4Linear load_q4_linear_sliced(L0Runtime& l0, const SafetensorsStore& st, const std::string& p, int K, int full_N, int slice_N) {
    const auto& tvq = st.get(p + ".q_pack");
    const auto& tvu = st.get(p + ".u_pack");
    const auto& tvd = st.get(p + ".d_row");
    int q_rows = K / 8;
    int u_rows = K / 64;
    if (tvq.shape[0] != q_rows || tvq.shape[1] != full_N || slice_N > full_N) {
        throw std::runtime_error("Fail-closed sliced linear mismatch for " + p);
    }
    std::vector<int32_t> q_sl((size_t)q_rows * slice_N);
    std::vector<uint16_t> u_sl((size_t)u_rows * slice_N);
    const int32_t* sq = reinterpret_cast<const int32_t*>(tvq.data);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
    for (int r = 0; r < q_rows; ++r) std::memcpy(q_sl.data() + (size_t)r * slice_N, sq + (size_t)r * full_N, (size_t)slice_N * 4);
    for (int r = 0; r < u_rows; ++r) std::memcpy(u_sl.data() + (size_t)r * slice_N, su + (size_t)r * full_N, (size_t)slice_N * 2);
    Q4Linear lin;
    lin.bits = 4; lin.K = K; lin.N = slice_N;
    lin.q_pack = l0.alloc_device(q_sl.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_sl.size() * 2, 64);
    lin.d_row  = l0.alloc_device((size_t)slice_N * 4, 64);
    if (st.has(p + ".bias_corr")) {
        const auto& tvb = st.get(p + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != full_N) {
            throw std::runtime_error("Fail-closed sliced bias_corr shape/dtype for " + p);
        }
        lin.bias_corr = l0.alloc_device((size_t)slice_N * 4, 64);
        l0.h2d(lin.bias_corr, tvb.data, (size_t)slice_N * 4);
    }
    l0.h2d(lin.q_pack, q_sl.data(), q_sl.size() * 4);
    l0.h2d(lin.u_pack, u_sl.data(), u_sl.size() * 2);
    l0.h2d(lin.d_row,  tvd.data, (size_t)slice_N * 4);
    l0.sync();
    return lin;
}

Q4HyperConn load_hc(L0Runtime& l0, const SafetensorsStore& st, const std::string& pfx,
                    int hc_dim, int hc_lr, bool has_inject, bool use_int8_hc,
                    const i8tiers::I8TierTable& i8, SafetensorsStore::H2DStream* stream = nullptr) {
    Q4HyperConn hc;
    hc.hc_norm   = upload_bf16(l0, st, pfx + ".hc_norm.weight", (size_t)hc_dim, stream);
    if (use_int8_hc && st.has(pfx + ".input_mix_weight_down.weight") && st.has(pfx + ".input_mix_weight_up.weight")) {
        hc.down_proj = load_bf16_as_int8_linear(l0, st, pfx + ".input_mix_weight_down.weight", hc_dim, hc_lr);
        hc.up_proj   = load_bf16_as_int8_linear(l0, st, pfx + ".input_mix_weight_up.weight",   hc_lr,  hc_dim);
    } else {
        // BF16 / XeBit4 / XeBit3, or a checkpoint INT8 tier: the generic launch_hc path serves it.
        hc.down_proj = load_q4_linear(l0, st, {pfx + ".input_mix_weight_down"}, hc_dim, hc_lr, i8, stream);
        hc.up_proj   = load_q4_linear(l0, st, {pfx + ".input_mix_weight_up"},   hc_lr,  hc_dim, i8, stream);
    }
    if (has_inject) {
        hc.inject_w = upload_bf16(l0, st, pfx + ".block_inject_weight.weight", (size_t)4 * hc_dim, stream);
    }
    return hc;
}

} // namespace

Q4Linear upload_bf16_rows_as_int8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K) {
    std::vector<int8_t> q;
    std::vector<float> sc;
    quantize_bf16_to_int8_rows(rows, N, K, q, sc);
    Q4Linear lin;
    lin.bits = 8;
    lin.group_size = 0;  // runtime row-INT8 VNNI: no checkpoint tier tag (q4_is_vnni_row_i8)
    lin.had_block = 0;
    lin.K = K;
    lin.N = N;
    auto qv = i8tiers::i8_pack_vnni(q.data(), N, K);
    lin.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    lin.d_row  = l0.alloc_device(sc.size() * sizeof(float), 64);
    l0.h2d(lin.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(lin.d_row,  sc.data(), sc.size() * sizeof(float));
    l0.sync();
    return lin;
}

Qwen4Engine::Qwen4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                         const std::string& ngram_path, int max_seq, int max_batch,
                         int tp_rank, int tp_size, const SafetensorsStore* shared_st,
                         const MoeCacheOptions& moe_cache, Q4KvLayout kv_layout, int layer_begin, int layer_end,
                         bool kv_unified, size_t kv_pool_bytes, int max_decode_batch)
    : l0_(l0), max_seq_(max_seq), max_batch_(max_batch), max_decode_batch_(std::clamp(max_decode_batch, 8, 32)),
      tp_rank_(tp_rank), tp_size_(tp_size), kv_layout_(kv_layout),
      kv_unified_(kv_unified), kv_pool_bytes_(kv_pool_bytes), kernel_dir_(kernel_dir),
      moe_opt_(moe_cache) {
    layer_begin_ = layer_begin;
    layer_end_ = layer_end;
    if (tp_size_ != 1 && (layer_begin != 0 || layer_end >= 0)) {
        throw std::runtime_error("Fail-closed: a pipeline stage (--pp) cannot also be a tensor-parallel rank (--tp)");
    }
    q4_kv_layout_check(kv_layout_);
    if (kv_asym() && (tp_size_ != 1 || layer_begin != 0 || layer_end >= 0)) {
        throw std::runtime_error("Fail-closed: KV layout " + q4_kv_layout_name(kv_layout_) + " runs on one unsharded engine (no --tp / --pp)");
    }
    // VER-014 opt-in: XE_GDN_SSTATE=fp32 (default, untouched) or bf16 (2.0x smaller S_state storage/traffic,
    // FP32 internal recurrence accumulators, strict dtype-tagged snapshots & graph keys).
    gdn_state_dtype_ = parse_gdn_sstate_dtype(std::getenv("XE_GDN_SSTATE"));
    if (gdn_state_dtype_ == GdnStateDtype::BF16 && tp_rank_ == 0 && layer_begin_ == 0) {
        std::fprintf(stderr, "[Qwen4] XE_GDN_SSTATE=bf16 active (BF16 S_state storage / FP32 recurrence accumulators, VER-014 canary)\n");
    }
    if (max_batch_ < 8) max_batch_ = 8;
    if (max_batch_ > 8192) max_batch_ = 8192;
    if (max_decode_batch_ > max_batch_) max_decode_batch_ = max_batch_;
    if (moe_opt_.enabled && max_decode_batch_ > 8) max_decode_batch_ = 8;
    if (moe_opt_.enabled && tp_size_ != 1) {
        throw std::runtime_error("Fail-closed: --moe-cache-slots supports --tp 1 only (got --tp " + std::to_string(tp_size_) + ")");
    }
    ue_print_ = env_flag_on("XE_LOG_UNIQUE_EXPERTS");
    ue_collect_ = ue_print_ || adaptive_k_u_enabled();
    ue_device_count_ = ue_collect_ && !ue_print_;
    if (ue_print_) use_graph_replay_ = false; // per-layer host dumps are host-dependent and cannot be captured in a replay graph
    load_kernels(kernel_dir);
    if (ue_device_count_ && (k_ue_mark_bitmap_ == nullptr || k_ue_popcount_clear_ == nullptr)) {
        ue_device_count_ = false;
        use_graph_replay_ = false;
        if (tp_rank_ == 0 && layer_begin_ == 0) {
            std::fprintf(stderr, "[Qwen4] WARNING: qwen4_ue_* kernels missing from kernel pack; falling back to host unique-expert telemetry (graph replay off)\n");
        }
    }
    load_multislot_kernels();
    const uint64_t alloc_before_weights = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
    model_dir_ = model_dir;
    load_config_and_weights(model_dir, ngram_path, shared_st);
    const uint64_t alloc_after_weights = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
    vram_weights_bytes_ = (alloc_after_weights >= alloc_before_weights) ? (alloc_after_weights - alloc_before_weights) : 0ULL;
    if ((kv_sym(Q4KvQuant::Int4) || kv_is_manifold() || kv_asym()) && cfg_.head_dim != 256) {
        throw std::runtime_error("Fail-closed: --kv-quant " + q4_kv_layout_name(kv_layout_) + " kernels require head_dim 256 (got " + std::to_string(cfg_.head_dim) + ")");
    }
    if (i8_tiers_needed_) load_i8_tier_kernels();
    alloc_scratch_and_kv();
    init_moe_cache();
    profile_enabled_ = env_flag_on("XE_SERVE_PROFILE");
    if (profile_enabled_) use_graph_replay_ = false;
    reset_state();
}

Qwen4Engine::~Qwen4Engine() {
    if (l0_.dma_fault_poisoned_) return;
    if (cpu_cold_pool_) {
        cpu_cold_pool_->drain_noexcept();
        moe_cpu_cold_release_holds_noexcept();
        cpu_cold_pool_.reset();
    }
    cancel_async_rank_snapshot();
    if (lm_router_ready_ev_) { zeEventDestroy(lm_router_ready_ev_); lm_router_ready_ev_ = nullptr; }
    if (lm_topk_d2h_ev_) { zeEventDestroy(lm_topk_d2h_ev_); lm_topk_d2h_ev_ = nullptr; }
    if (lm_route_ev_pool_) { zeEventPoolDestroy(lm_route_ev_pool_); lm_route_ev_pool_ = nullptr; }
    if (lm_meta_h2d_ev_) { zeEventDestroy(lm_meta_h2d_ev_); lm_meta_h2d_ev_ = nullptr; }
    if (lm_meta_spare_ev_) { zeEventDestroy(lm_meta_spare_ev_); lm_meta_spare_ev_ = nullptr; }
    if (lm_meta_ev_pool_) { zeEventPoolDestroy(lm_meta_ev_pool_); lm_meta_ev_pool_ = nullptr; }
    if (d_ms_reg_ || d_ms_tbl_ || h_ms_reg_) {
        const size_t bytes = (size_t)8 * (size_t)ms_reg_layers_ * (size_t)kMsRows * sizeof(uint64_t);
        try {
            if (d_ms_tbl_) { l0_.free_device(d_ms_tbl_, bytes); d_ms_tbl_ = nullptr; }
            if (d_ms_reg_) { l0_.free_device(d_ms_reg_, bytes); d_ms_reg_ = nullptr; }
            if (h_ms_reg_) { l0_.free_host(h_ms_reg_); h_ms_reg_ = nullptr; }
        } catch (...) {}
    }
    try {
        if (d_slice_hc_stash_) { l0_.free_device(d_slice_hc_stash_, d_slice_hc_stash_bytes_); d_slice_hc_stash_ = nullptr; d_slice_hc_stash_bytes_ = 0; }
        if (d_slice_ple_stash_) { l0_.free_device(d_slice_ple_stash_, d_slice_ple_stash_bytes_); d_slice_ple_stash_ = nullptr; d_slice_ple_stash_bytes_ = 0; }
        if (d_slice_positions_) { l0_.free_device(d_slice_positions_, d_slice_positions_bytes_); d_slice_positions_ = nullptr; d_slice_positions_bytes_ = 0; }
        if (d_slice_mrope_pos_) { l0_.free_device(d_slice_mrope_pos_, d_slice_mrope_pos_bytes_); d_slice_mrope_pos_ = nullptr; d_slice_mrope_pos_bytes_ = 0; }
        if (d_slice_dflash_taps_stash_) { l0_.free_device(d_slice_dflash_taps_stash_, d_slice_dflash_taps_stash_bytes_); d_slice_dflash_taps_stash_ = nullptr; d_slice_dflash_taps_stash_bytes_ = 0; }
    } catch (...) {}
    if (moe_slots_ > 0 && (moe_stats_.hits + moe_stats_.misses + moe_stats_.pre_hits + moe_stats_.pre_misses +
                           moe_cpu_cold_stats_.cpu_evals) > 0) {
        std::fprintf(stderr, "%s\n", moe_cache_summary().c_str());
    }
    if (moe_hot_) moe_hot_save("shutdown");
}

void Qwen4Engine::load_kernels(const std::string& kdir) {
    hc_fast_   = env_switch("XE_HC_FAST", false);
    const char* hc_fast_env = std::getenv("XE_HC_FAST");
    const bool hc_fast_zero = (hc_fast_env != nullptr && std::atoi(hc_fast_env) == 0);
    // Live B70 A/B (2x B70 NO_P2P): XE_HC_ROT_FUSE=1 regressed M=1 serial (-6.1 tok/s) and M=8 verify (+0.84 ms).
    // Keep opt-in via XE_HC_ROT_FUSE=1 (or XE_HC_FAST=1) for A/B testing.
    hc_rot_fuse_ = hc_fast_ || (env_switch("XE_HC_ROT_FUSE", false) && !hc_fast_zero);
    attn_pf_   = env_switch("XE_ATTN_PF", true);
    attn_xmx_  = env_switch("XE_ATTN_XMX", true);
    topk_fast_ = env_switch("XE_TOPK_FAST", true);
    mod_ops_    = l0_.load_module(kdir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_gdn_    = l0_.load_module(kdir, "qwen3_gdn", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_     = l0_.load_module(kdir, "qwen4_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_128_ = l0_.load_module(kdir, "qwen4_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_q4m_    = l0_.load_module(kdir, "qwen4_moe_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_q4m128_ = l0_.load_module(kdir, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_dpas_   = l0_.load_module(kdir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_dec_    = l0_.load_module(kdir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_x3_     = l0_.load_module(kdir, "xebit3_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_x3_128_ = l0_.load_module(kdir, "xebit3_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");

    // Qwen4-specific kernels
    k_embed_rep4_   = l0_.get_kernel(mod_q4_, "qwen4_embed_repeat4_bf16");
    k_hc_comb_norm_ = l0_.get_kernel(mod_q4_, "qwen4_hc_combine_grouped_rmsnorm_bf16");
    k_hc_comb_norm_gen_ = l0_.try_get_kernel(mod_q4_, "qwen4_hc_combine_grouped_rmsnorm_gen_bf16");
    k_hc_comb_only_ = l0_.get_kernel(mod_q4_, "qwen4_hc_combine_only_bf16");
    k_hc_silu_inj_  = l0_.get_kernel(mod_q4_, "qwen4_hc_silu_and_inject_bf16");
    k_hc_up_mix_    = l0_.get_kernel(mod_q4_, "qwen4_hc_up_gate_mix_bf16");
    k_hc_comb_norm_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_inj_bf16");
    k_hc_down_silu_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_silu_inj_bf16");
    k_hc_up_mix_fused_  = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_mix_fused_bf16");
    k_i8_gemm_fast_        = l0_.get_kernel(mod_q4_, "qwen4_i8_gemm_xmx_fast");
    k_idx_score_xmx_       = l0_.get_kernel(mod_q4_,     "qwen4_qsa_indexer_score_xmx_bf16");
    if (env_switch("XE_QSA_IDX_SCORE_NB4", true)) {
        k_idx_score_xmx_nb4_ = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_score_xmx_bf16_nb4");
    }
    k_hc_comb_norm_q8_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_actq8_inj_bf16");
    k_hc_comb_norm_q8_inj_ar_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_actq8_inj_ar_bf16");
    k_hc_comb_norm_q8_inj_ar_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_actq8_inj_ar_host_bf16");
    k_hc_comb_norm_inj_ar_host_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_inj_ar_host_bf16");
    k_gdn_conv_pre_        = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_prefill_bf16");
    k_gdn_conv_commit_     = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_commit_ring_bf16");
    k_hc_lr_actq8_         = l0_.get_kernel(mod_q4_128_, "qwen4_hc_lr_actq8");
    k_hc_down_vnni_pre_    = l0_.get_kernel(mod_q4_,     "qwen4_hc_down_i8_vnni_pre");
    k_hc_up_vnni_pre_      = l0_.get_kernel(mod_q4_,     "qwen4_hc_up_i8_vnni_pre");
    k_hc_down_vnni_dec_    = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_i8_vnni_dec");
    k_hc_up_vnni_dec_      = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_i8_vnni_dec");
    k_lm_head_actq8_       = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_actq8");
    k_lm_head_i8_vnni_     = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_topk64_s1_           = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_           = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2");
    k_ue_mark_bitmap_      = l0_.try_get_kernel(mod_q4_128_, "qwen4_ue_mark_bitmap");
    k_ue_popcount_clear_   = l0_.try_get_kernel(mod_q4_128_, "qwen4_ue_popcount_clear");
    if (hc_fast_) {
        k_hc_down_vnni_dec_sk_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_i8_vnni_dec_sk");
        k_hc_up_vnni_dec_f_    = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_i8_vnni_dec_f");
    }
    if (topk_fast_) {
        k_topk64_s1_fast_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1_fast");
        k_topk64_s2_fast_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2_fast");
    }
    k_qsa_xmx_pre_v2_      = l0_.get_kernel(mod_q4_,     "qwen4_qsa_xmx_prefill_v2");
    k_qsa_xmx_pre_v2_i8_   = l0_.try_get_kernel(mod_q4_,     "qwen4_qsa_xmx_prefill_v2_i8");
    k_gdn_wy_prep_         = l0_.get_kernel(mod_q4_,     "qwen4_gdn_wy_prep_c64");
    k_gdn_conv_wy_prep_    = l0_.try_get_kernel(mod_q4_, "qwen4_gdn_conv_wy_prep_c64");
    k_gdn_wy_recur_        = l0_.get_kernel(mod_q4_,     "qwen4_gdn_wy_recur_c64");
    k_gdn_wy_recur_v2_     = l0_.try_get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64_v2");
    k_fwht128_bf16_        = l0_.get_kernel(mod_q4m128_, "qwen4_fwht128_bf16");
    k_moe_x4_gu_prerot_    = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot");
    k_moe_x4_dn_red_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot");
    k_moe_x4_gu_sh_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot_sh");
    k_moe_x4_dn_sh_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_sh");
    k_moe_group_m8_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_group_m8");
    k_moe_group_m16_       = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_group_m16");
    k_moe_x4_gu_grp_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot_grp");
    k_moe_x4_dn_grp_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_grp");
    k_moe_x4_dn_grp_routed_= l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_grp_routed");
    k_moe_x4_gu_bf16_xmx_grp_ = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_bf16_xmx_grp");
    k_moe_x4_dn_bf16_xmx_grp_ = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_bf16_xmx_grp");
    k_moe_x4_gu_bf16_xmx_grp_m16_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_bf16_xmx_grp_m16");
    k_moe_x4_dn_bf16_xmx_grp_m16_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_down_bf16_xmx_grp_m16");
    k_moe_x3_gu_prerot_    = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_gu_silu_prerot");
    k_moe_x3_dn_red_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_down_red_prerot");
    k_moe_x3_gu_fast_      = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x3_gu_silu_prerot_fast");
    k_moe_x4_gu_fast_      = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot_fast");
    k_moe_x4_dn_fast_      = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_fast");
    k_moe_x3_dn_fast_      = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x3_down_red_prerot_fast");
    k_moe_x4_dn_fast_m2_             = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_fast_m2");
    k_moe_x4_gu_bf16_xmx_grp_routed_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed");
    k_moe_x4_dn_bf16_xmx_grp_routed_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_down_bf16_xmx_grp_routed");
    k_moe_x4_gu_bf16_xmx_grp_routed_m16_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed_m16");
    k_moe_x4_dn_bf16_xmx_grp_routed_m16_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_down_bf16_xmx_grp_routed_m16");
    k_moe_x4_gu_had128_fast_         = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_had128_prerot_fast");
    k_moe_x4_gu_had128_bf16_xmx_grp_routed_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp_routed");
    k_moe_x4_gu_had128_sh_           = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_had128_prerot_sh");
    k_moe_x4_gu_had128_bf16_xmx_grp_ = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp");
    {
        const char* e = std::getenv("XE_NO_MOE_DEC_FAST");
        const bool all_fast_present =
            k_moe_x3_gu_fast_ != nullptr &&
            k_moe_x4_gu_fast_ != nullptr &&
            k_moe_x4_dn_fast_ != nullptr &&
            k_moe_x3_dn_fast_ != nullptr &&
            k_moe_x4_dn_fast_m2_ != nullptr &&
            k_moe_x4_gu_bf16_xmx_grp_routed_ != nullptr &&
            k_moe_x4_dn_bf16_xmx_grp_routed_ != nullptr;
        moe_dec_fast_ = all_fast_present && !(e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
    }
    moe_grp_verify_ = env_switch("XE_MOE_GRP_VERIFY", true);
    minv_m_max_     = env_switch("XE_VERIFY_MINV", true) ? 8 : 4;
    {
        // Both legacy switches keep every M <= 8 BF16 GEMV of N > 1024 on qwen4_bf16_gemv_m: follow them.
        const bool ple_fast_ok = (minv_m_max_ == 8) && !env_flag_on("XE_NO_BF16_FAST");
        ple_fast_gemv_ = env_switch("XE_PLE_FAST_GEMV", ple_fast_ok);
        if (ple_fast_gemv_ && !ple_fast_ok) {
            throw std::runtime_error("XE_PLE_FAST_GEMV=1 conflicts with XE_VERIFY_MINV=0 / XE_NO_BF16_FAST (fail-closed)");
        }
    }
    use_xmx_dense_  = env_switch("XE_QWEN4_XMX_DENSE", true);
    k_x4_bf16_dpas_m1_sk16_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m1_sk16_n1");
    k_x4_bf16_dpas_m1_sk4_   = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m1_sk4_n2");
    k_x4_bf16_dpas_m4_sk16_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m4_sk16_n1");
    k_x4_bf16_dpas_m4_sk4_   = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m4_sk4_n2");
    k_x4_bf16_dpas_m8_sk16_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m8_sk16_n1");
    k_x4_bf16_dpas_m8_sk4_   = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m8_sk4_n2");
    k_x4_bf16_dpas_m16_sk16_ = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m16_sk16_n1");
    k_x4_bf16_dpas_m16_sk4_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m16_sk4_n2");
    if (const char* bx = std::getenv("XE_MOE_BF16_XMX")) {
        const std::string v(bx);
        if (v != "0" && v != "1" && v != "2")
            throw std::runtime_error("XE_MOE_BF16_XMX must be 0, 1, or 2 (got '" + v + "')");
        moe_bf16_xmx_ = std::stoi(v);
    }
    for (int m = 1; m <= 8; ++m) {
        k_x4_dec_prerot_[m]     = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_m" + std::to_string(m));
        k_x4_dec_prerot_s16_[m] = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_s16_m" + std::to_string(m));
        k_x4_dec_prerot_s8_[m]  = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_s8_m" + std::to_string(m));
        k_bf16_gemv_s8_[m]      = l0_.get_kernel(mod_q4_128_, "qwen4_bf16_gemv_s8_m" + std::to_string(m));
        k_bf16_gemv_s16_[m]     = l0_.get_kernel(mod_q4_128_, "qwen4_bf16_gemv_s16_m" + std::to_string(m));
    }
    k_moe_w4a8_tile64_     = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w4a8_dpas_tile64_bf16");
    k_moe_w4a8_tile128_    = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w4a8_dpas_tile128_bf16");
    k_moe_w3a8_tile128_    = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w3a8_dpas_tile128_bf16");
    // Track 2: fused gate_up + SiLU*up + FWHT128 + actq8, one stamped kernel per I (slot I / 128 - 1).
    k_moe_w4a8_gu_silu_[0]    = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_i128");
    k_moe_w4a8_gu_silu_[1]    = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_i256");
    k_moe_w4a8_gu_silu_[2]    = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_i384");
    k_moe_w4a8_gu_silu_[3]    = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8");
    k_moe_w4a8_gu_silu_v3_[0] = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i128");
    k_moe_w4a8_gu_silu_v3_[1] = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i256");
    k_moe_w4a8_gu_silu_v3_[2] = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i384");
    k_moe_w4a8_gu_silu_v3_[3] = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_gu_silu_had128_actq8_v3");
    k_moe_w3a8_gu_silu_i512_  = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512");
    k_moe_w3a8_gu_silu_i640_  = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w3a8_gu_silu_had128_actq8_i640");
    k_moe_w4a8_tile256_    = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_w4a8_dpas_tile256_bf16");
    k_moe_bucket_hist_     = l0_.get_kernel(mod_q4m128_, "qwen4_moe_bucket_slm_hist");
    k_moe_bucket_scatter_  = l0_.get_kernel(mod_q4m128_, "qwen4_moe_bucket_slm_scatter");
    k_moe_gather_bf16_     = l0_.get_kernel(mod_q4m128_, "qwen4_moe_gather_bf16");
    k_silu_mul_vec_        = l0_.get_kernel(mod_q4m128_, "qwen4_silu_mul_vec_bf16");
    k_moe_w3a8_tile64_     = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w3a8_dpas_tile64_bf16");
    k_moe_gather_i8_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_gather_i8");
    k_moe_gather_i8_tok_   = l0_.try_get_kernel(mod_q4m128_, "qwen4_moe_gather_i8_tok");
    k_moe_silu_actq8_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_silu_actq8_had128");
    k_moe_x4_gu_silu_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gate_up_silu_pair_had128");
    k_moe_x3_gu_silu_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_gate_up_silu_pair_had128");
    k_tp_ar_small_         = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_small_bf16");
    k_tp_ar_small_rows_    = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_ar_small_rows_bf16");
    k_tp_ar_scatter_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_scatter_bf16");
    k_tp_barrier_          = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_peer");
    k_tp_ar_reduce_        = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_reduce_bf16");
    k_tp_rs_scatter_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_scatter_rows_bf16");
    k_tp_rs_reduce_        = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_reduce_rows_bf16");
    k_tp_ag_rows_          = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_rows_bf16");
    k_tp_ar_host_small_    = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_small_bf16");
    k_tp_barrier_host_     = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_host");
    k_tp_ar_host_reduce_   = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_reduce_bf16");
    k_tp_rs_host_pipe_     = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_host_pipe_bf16");
    k_tp_ag_host_pipe_     = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_host_pipe_bf16");
    k_tp_quant_i8_         = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_quant_bf16_to_i8_blk128");
    k_tp_dequant_i8_       = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_dequant_add_i8_blk128_bf16");
    k_tp_quant_slice_i8_   = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_quant_slice_i8_blk128");
    k_tp_rs_dequant_sum2_i8_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_rs_dequant_sum2_i8_bf16");
    k_tp_ag_dequant_i8_    = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_ag_dequant_i8_bf16");
    k_bf16_lin_     = l0_.get_kernel(mod_q4_, "qwen4_bf16_linear");
    k_bf16_gemm_fast_ = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_fast");
    k_bf16_gemm_v2_   = l0_.try_get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_v2");
    k_bf16_gemv_m_  = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemv_m");
    k_router_from_lg_= l0_.get_kernel(mod_q4_128_, "qwen4_router_topk8_from_logits");
    k_router_group_m8_= l0_.get_kernel(mod_q4_128_, "qwen4_router_topk8_group_m8");
    k_router_group_m16_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_router_topk8_group_m16");
    k_router_gemv_m1_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_router_gemv_topk8_m1");
    k_router_gemv_grp_m8_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_router_gemv_topk8_group_m8");
    k_router_gemv_grp_m16_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_router_gemv_topk8_group_m16");
    no_m16_single_pass_ = env_switch("XE_NO_M16_SINGLE_PASS", false);
    k_router_gen_     = l0_.try_get_kernel(mod_q4_128_, "qwen4_router_topk_from_logits_gen");
    k_lm_head_gemv_ = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_ple_gate_norm_= l0_.get_kernel(mod_q4_, "qwen4_ple_gate_norm_bf16");
    k_ple_conv_add_ = l0_.get_kernel(mod_q4_, "qwen4_ple_dilated_conv_add_bf16");
    k_gdn_norm_sig_ = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_norm_sigmoid_gate_bf16");
    k_gdn_norm_had_ = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_norm_sigmoid_gate_had128_bf16");
    k_attn_gate_had_= l0_.get_kernel(mod_q4_128_, "qwen4_attn_gate_mul_had128_bf16");
    k_gdn_norm_had_actq8_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_norm_sigmoid_gate_had128_actq8");
    k_gdn_norm_sig_fwht128_actq_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_norm_sig_fwht128_actq");
    k_attn_gate_had_actq8_= l0_.try_get_kernel(mod_q4_128_, "qwen4_attn_gate_mul_had128_actq8");
    k_gdn_prep_qkab_= l0_.get_kernel(mod_q4_128_, "qwen4_gdn_prep_qkab_f32");
    k_gdn_step_pipe_= l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_pipelined_f32");
    k_gdn_step_m8_  = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_f32");
    k_gdn_conv_m8_  = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_m8_bf16");
    k_gdn_core_m1_  = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_decode_core_m1");
    k_gdn_core_m8_  = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_core_m8");
    use_gdn_fast_m8_ = env_switch("XE_GDN_FAST_M8", true);
    k_idx_qk_prep_  = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_qk_prep_bf16");
    k_idx_pool_     = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_pool_groups_bf16");
    k_idx_qk_pool_  = l0_.try_get_kernel(mod_q4_128_, "qwen4_qsa_indexer_qk_pool_bf16");
    k_idx_score_    = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_score_f32");
    k_idx_topk512_  = l0_.get_kernel(mod_q4_128_, "qwen4_qsa_topk512_select");
    k_idx_topk_hist_= l0_.get_kernel(mod_q4_128_, "qwen4_qsa_topk512_hist");
    k_idx_topk_collect_ = l0_.get_kernel(mod_q4_128_, "qwen4_qsa_topk512_collect");
    k_qsa_sparse_s1_= l0_.get_kernel(mod_q4_128_, "qwen4_qsa_sparse_attn_stage1");
    k_qsa_sparse_s1_i8_= l0_.try_get_kernel(mod_q4_128_, "qwen4_qsa_sparse_attn_stage1_i8");
    k_qsa_tile8_union_ = l0_.get_kernel(mod_q4_, "qwen4_qsa_tile8_union");
    k_moe_red_sh_   = l0_.get_kernel(mod_q4_128_, "qwen4_moe_reduce_add_shared_bf16");
    k_moe_red_sh_inv_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_moe_reduce_add_shared_inv_bf16");
    k_moe_red_sh_inv_w_ = l0_.try_get_kernel(mod_q4m_, "qwen4_moe_reduce_add_shared_inv_w_bf16");
    k_mtp_pre_norms_= l0_.get_kernel(mod_q4_, "qwen4_mtp_pre_fc_norms_bf16");
    k_mtp_add_emb_  = l0_.get_kernel(mod_q4_, "qwen4_mtp_add_fc_embed_bf16");
    k_bf16_to_f32_  = l0_.get_kernel(mod_q4_, "qwen4_bf16_to_f32");
    // try_get_kernel: a stale prebuilt kernel pack without the LoRA kernels must keep serving non-LoRA
    // models unchanged; --lora itself fails closed in load_config_and_weights when either is missing.
    k_lora_a_proj_  = l0_.try_get_kernel(mod_q4_, "q4_lora_a_proj_bf16_f32");
    k_lora_b_add_   = l0_.try_get_kernel(mod_q4_, "q4_lora_b_add_f32_bf16");
    k_lora_lmh_add_ = l0_.try_get_kernel(mod_q4_, "q4_lora_lmhead_add_f32");

    // Reused GDN & Attention & LM head kernels
    k_gdn_conv_     = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_bf16");
    k_gdn_step_     = l0_.get_kernel(mod_gdn_, "qwen3_gdn_step_f32");
    if (gdn_state_dtype_ == GdnStateDtype::BF16) {
        k_gdn_wy_recur_    = l0_.try_get_kernel(mod_q4_,     "qwen4_gdn_wy_recur_c64_bf16s");
        k_gdn_wy_recur_v2_ = l0_.try_get_kernel(mod_q4_,     "qwen4_gdn_wy_recur_c64_bf16s_v2");
        k_gdn_step_pipe_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_step_pipelined_bf16s");
        k_gdn_step_m8_   = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_bf16s");
        k_gdn_core_m1_   = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_decode_core_m1_bf16s");
        k_gdn_core_m8_   = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_core_m8_bf16s");
        k_gdn_step_      = l0_.try_get_kernel(mod_gdn_,    "qwen3_gdn_step_bf16s");
        std::vector<std::string> missing_bf16s;
        if (k_gdn_wy_recur_  == nullptr) missing_bf16s.push_back("qwen4_gdn_wy_recur_c64_bf16s");
        if (k_gdn_step_pipe_ == nullptr) missing_bf16s.push_back("qwen4_gdn_step_pipelined_bf16s");
        if (k_gdn_step_m8_   == nullptr) missing_bf16s.push_back("qwen4_gdn_step_m8_bf16s");
        if (k_gdn_core_m1_   == nullptr) missing_bf16s.push_back("qwen4_gdn_decode_core_m1_bf16s");
        if (k_gdn_core_m8_   == nullptr) missing_bf16s.push_back("qwen4_gdn_core_m8_bf16s");
        if (k_gdn_step_      == nullptr) missing_bf16s.push_back("qwen3_gdn_step_bf16s");
        if (!missing_bf16s.empty()) {
            std::string msg = "Fail-closed: XE_GDN_SSTATE=bf16 requires BF16 S_state kernel(s) missing from the loaded kernel pack:";
            for (const auto& k : missing_bf16s) msg += " " + k;
            msg += ". Rebuild kernels with ./kernels/build_all.sh or unset XE_GDN_SSTATE.";
            throw std::runtime_error(msg);
        }
    }
    k_qkv_gate_rope_= l0_.get_kernel(mod_gdn_, "qwen3_qkv_gate_norm_rope_store_bf16");
    k_qkv_gate_rope_i8_= l0_.try_get_kernel(mod_q4_128_, "qwen4_qkv_gate_norm_rope_store_i8");
    mod_vis_        = l0_.load_module(kdir, "qwen4_vision");
    k_qkv_gate_mrope_= l0_.get_kernel(mod_vis_, "qwen4_qkv_gate_norm_mrope_store_bf16");
    k_qkv_gate_mrope_i8_= l0_.try_get_kernel(mod_q4_128_, "qwen4_qkv_gate_norm_mrope_store_i8");
    k_idx_qk_mrope_ = l0_.get_kernel(mod_vis_, "qwen4_qsa_indexer_qk_mrope_bf16");
    k_idx_pool_mrope_ = l0_.get_kernel(mod_vis_, "qwen4_qsa_indexer_pool_mrope_bf16");
    k_attn_gate_mul_= l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_bf16");
    k_attn_dec_s1_  = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d256");
    if (attn_pf_) k_attn_dec_s1_ = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d256_pf");
    if (attn_xmx_) {
        k_attn_dec_s1_xmx_ = l0_.get_kernel(mod_ops_, "attn_gqa_xmx_d256");
        k_ms_attn_s1_xmx_  = l0_.try_get_kernel(mod_ops_, "qwen4_ms_attn_gqa_xmx_d256_s1");
        if (k_ms_attn_s1_xmx_ != nullptr) {
            ze_check(zeKernelSetIndirectAccess(k_ms_attn_s1_xmx_, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                     "zeKernelSetIndirectAccess(ms_attn_xmx)");
        }
    }
    k_attn_dec_s1_i8_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_attn_gqa_i8_d256");
    if (kv_sym(Q4KvQuant::Int8)) {
        std::vector<std::string> missing_i8;
        if (k_qsa_xmx_pre_v2_i8_ == nullptr) missing_i8.push_back("qwen4_qsa_xmx_prefill_v2_i8");
        if (k_qsa_sparse_s1_i8_ == nullptr) missing_i8.push_back("qwen4_qsa_sparse_attn_stage1_i8");
        if (k_qkv_gate_rope_i8_ == nullptr) missing_i8.push_back("qwen4_qkv_gate_norm_rope_store_i8");
        if (k_qkv_gate_mrope_i8_ == nullptr) missing_i8.push_back("qwen4_qkv_gate_norm_mrope_store_i8");
        if (k_attn_dec_s1_i8_ == nullptr) missing_i8.push_back("qwen4_attn_gqa_i8_d256");
        if (!missing_i8.empty()) {
            std::string msg = "Fail-closed: --kv-quant int8 requires v0.6.0 kernel(s) missing from the loaded kernel pack:";
            for (const auto& k : missing_i8) msg += " " + k;
            msg += ". Rebuild the v0.6.0 kernel pack with ./kernels/build_all.sh or use --kv-quant bf16.";
            throw std::runtime_error(msg);
        }
    }
    if (kv_sym(Q4KvQuant::Int4)) {
        // load_module / get_kernel throw on a kernel pack without this module: no silent BF16 fallback.
        mod_kv_i4_     = l0_.load_module(kdir, "qwen4_kv_int4", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_kv_i4_128_ = l0_.load_module(kdir, "qwen4_kv_int4_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_qkv_gate_rope_i4_  = l0_.get_kernel(mod_kv_i4_128_, "qwen4_qkv_gate_norm_rope_store_i4");
        k_qkv_gate_mrope_i4_ = l0_.get_kernel(mod_kv_i4_128_, "qwen4_qkv_gate_norm_mrope_store_i4");
        k_attn_dec_s1_i4_    = l0_.get_kernel(mod_kv_i4_128_, "qwen4_attn_gqa_i4_d256");
        k_qsa_sparse_s1_i4_  = l0_.get_kernel(mod_kv_i4_128_, "qwen4_qsa_sparse_attn_stage1_i4");
        k_qsa_xmx_pre_v2_i4_ = l0_.get_kernel(mod_kv_i4_, "qwen4_qsa_xmx_prefill_v2_i4");
    }
    if (kv_is_manifold()) {
        const std::string bs = std::to_string(q4_kv_manifold_bits(kv_layout_.k_quant));
        mod_kv_mf_     = l0_.load_module(kdir, "qwen4_kv_manifold", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_kv_mf_128_ = l0_.load_module(kdir, "qwen4_kv_manifold_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_qkv_gate_rope_mf_  = l0_.get_kernel(mod_kv_mf_128_, "qwen4_qkv_gate_norm_rope_store_m" + bs);
        k_qkv_gate_mrope_mf_ = l0_.get_kernel(mod_kv_mf_128_, "qwen4_qkv_gate_norm_mrope_store_m" + bs);
        k_attn_dec_s1_mf_    = l0_.get_kernel(mod_kv_mf_128_, "qwen4_attn_gqa_m" + bs + "_d256");
        k_qsa_sparse_s1_mf_  = l0_.get_kernel(mod_kv_mf_128_, "qwen4_qsa_sparse_attn_stage1_m" + bs);
        k_qsa_xmx_pre_v2_mf_ = l0_.get_kernel(mod_kv_mf_,     "qwen4_qsa_xmx_prefill_v2_m" + bs);
    }
    k8v4_xmx_prefill_ = q4_k8v4_xmx_prefill_enabled(std::getenv("XE_K8V4_XMX_PREFILL"));
    if (kv_asym()) {
        mod_kv_mf_128_ = l0_.load_module(kdir, "qwen4_kv_manifold_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_qkv_gate_rope_asym_ = l0_.get_kernel(mod_kv_mf_128_, "qwen4_qkv_gate_rope_ki8_vmf4");
        k_attn_dec_s1_asym_   = l0_.get_kernel(mod_kv_mf_128_, "qwen4_attn_gqa_ki8_vmf4_d256");
        k_qsa_sparse_s1_asym_ = l0_.get_kernel(mod_kv_mf_128_, "qwen4_qsa_sparse_s1_ki8_vmf4");
        if (k8v4_xmx_prefill_) {
            mod_kv_mf_ = l0_.load_module(kdir, "qwen4_kv_manifold", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
            k_qsa_xmx_pre_v2_asym_ = l0_.try_get_kernel(mod_kv_mf_, "qwen4_qsa_xmx_prefill_v2_ki8_vmf4");
            if (k_qsa_xmx_pre_v2_asym_ == nullptr) {
                throw std::runtime_error(
                    "Fail-closed: --kv-quant k8v4 XMX prefill requires qwen4_qsa_xmx_prefill_v2_ki8_vmf4, "
                    "missing from the loaded qwen4_kv_manifold kernel pack. "
                    "Rebuild the kernel pack with ./kernels/build_all.sh or set XE_K8V4_XMX_PREFILL=0.");
            }
            // Single-pass gqa = 12 prefill (launch_qsa uses it only when Hq / Hkv == 12); XE_QSA_G12_SINGLE_PASS=0 keeps
            // the two 8-head passes.
            if (env_switch("XE_QSA_G12_SINGLE_PASS", true)) {
                k_qsa_xmx_pre_v2_asym_g12_ = l0_.get_kernel(mod_kv_mf_, "qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12");
            }
        }
    }
    k_attn_dec_s2_  = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_stage2");
    k_attn_pre_     = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d256");
    k_silu_mul_     = l0_.get_kernel(mod_ops_, "silu_mul_bf16");
    k_res_add_      = l0_.get_kernel(mod_ops_, "residual_add_bf16");
    k_lm_head_      = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_lm_head_xmx_  = l0_.get_kernel(mod_ops_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_    = l0_.get_kernel(mod_ops_, "argmax_f32_stage1");
    k_argmax_s2_    = l0_.get_kernel(mod_ops_, "argmax_reduce_stage2");
    k_topk_s1_      = l0_.get_kernel(mod_ops_, "topk_f32_stage1");
    k_topk_s2_      = l0_.get_kernel(mod_ops_, "topk_f32_stage2");
    k_mass_s1_      = l0_.get_kernel(mod_ops_, "logit_mass_f32_stage1");
    k_mass_s2_      = l0_.get_kernel(mod_ops_, "logit_mass_f32_stage2");

    // Dense XeBit4 / XeBit3
    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
    }
    k_fwht128_actq_   = l0_.get_kernel(mod_dec_,  "fused_fwht128_actq");
    k_fwht128_actq16_ = l0_.get_kernel(mod_dec_,  "fused_fwht128_actq16");
    k_dpas_m8_sk4_128_= l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_= l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m32_sk4");
    k_dpas_m64_       = l0_.get_kernel(mod_dpas_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_  = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_      = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16");
    k_dpas_m256_      = l0_.try_get_kernel(mod_dpas_, "hf_dpas_m256_n256");

    k_x3_dec128_m1_   = l0_.get_kernel(mod_x3_128_, "xebit3_decode_fused_m1");
    k_x3_dpas_m8_128_ = l0_.get_kernel(mod_x3_128_, "xebit3_dpas_m8_sk4");
    k_x3_dpas_m16_128_= l0_.get_kernel(mod_x3_128_, "xebit3_dpas_m16_sk4");
    k_x3_dpas_m32_    = l0_.get_kernel(mod_x3_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m64_    = l0_.get_kernel(mod_x3_, "xebit3_dpas_m64_n16_wg16");
    k_x3_dpas_m128_wg8_= l0_.get_kernel(mod_x3_, "xebit3_dpas_m128_n16_wg8");
    k_x3_dpas_m128_   = l0_.get_kernel(mod_x3_, "xebit3_dpas_m128_n16");
    k_x3_dpas_m256_   = l0_.try_get_kernel(mod_x3_, "xebit3_dpas_m256_n256");

    // MoE kernels (128-GRF 0-spill for M=1..8 AND 32-tok W4A8/W3A8 XMX DPAS prefill!)
    k_moe_x4_pair_   = l0_.get_kernel(mod_dec_, "hf_moe_pair_had128_bf16");
    k_moe_x3_pair_   = l0_.get_kernel(mod_q4m128_, "qwen4_moe_xebit3_pair_had128_bf16");
    k_moe_bzero_     = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_zero");
    k_moe_bcount_    = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_count");
    k_moe_bscan32_   = l0_.get_kernel(mod_q4m128_, "qwen4_moe_bucket_scan_par");
    k_moe_bscatter_  = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scatter");
    k_moe_actq8_     = l0_.get_kernel(mod_q4m128_, "qwen4_moe_actq8_scatter_had128");
}

void Qwen4Engine::load_multislot_kernels() {
    const bool aot = !l0_.force_spirv_ && !l0_.arch_tag_.empty() &&
                     std::ifstream(kernel_dir_ + "/qwen4_multislot_" + l0_.arch_tag_ + ".bin", std::ios::binary).good();
    const bool spv = std::ifstream(kernel_dir_ + "/qwen4_multislot.spv", std::ios::binary).good();
    if (!aot && !spv) {
        if (tp_rank_ == 0)
            std::fprintf(stderr, "[Qwen4] Notice: kernel pack has no qwen4_multislot module; multi-slot decode keeps per-slot launches (rebuild: bash kernels/build_all.sh).\n");
        return;
    }
    try {
        mod_q4_ms_ = l0_.load_module(kernel_dir_, "qwen4_multislot",
                                     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Qwen4] Notice: batched multi-slot decode off, qwen4_multislot did not load: %s\n", e.what());
        return;
    }
    k_ms_build_        = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_build_tables");
    if (gdn_state_dtype_ == GdnStateDtype::BF16) {
        k_ms_gdn_core_ = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_gdn_decode_core_m1_bf16s");
    } else {
        k_ms_gdn_core_ = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_gdn_decode_core_m1");
    }
    k_ms_attn_s1_      = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_attn_gqa_bf16_d256_s1");
    k_ms_attn_s1_i8_   = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_attn_gqa_i8_d256_s1");
    k_ms_attn_s2_      = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_attn_stage2");
    k_ms_qkv_rope_     = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_qkv_gate_rope_store_bf16");
    k_ms_qkv_rope_i8_  = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_qkv_gate_rope_store_i8");
    k_ms_idx_qk_prep_  = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_idx_qk_prep");
    k_ms_idx_pool_     = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_idx_pool");
    k_ms_idx_score_    = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_idx_score_f32");
    k_ms_sparse_s1_    = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_qsa_sparse_s1");
    k_ms_sparse_s1_i8_ = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_qsa_sparse_s1_i8");
    k_ms_lmh_row_      = l0_.try_get_kernel(mod_q4_ms_, "qwen4_ms_lm_head_row_w8a16");
    if (k_ms_build_ == nullptr || k_ms_gdn_core_ == nullptr || k_ms_attn_s1_ == nullptr ||
        k_ms_attn_s1_i8_ == nullptr || k_ms_attn_s2_ == nullptr || k_ms_qkv_rope_ == nullptr ||
        k_ms_qkv_rope_i8_ == nullptr || k_ms_idx_qk_prep_ == nullptr || k_ms_idx_pool_ == nullptr ||
        k_ms_idx_score_ == nullptr || k_ms_sparse_s1_ == nullptr || k_ms_sparse_s1_i8_ == nullptr) {
        std::fprintf(stderr, "[Qwen4] Notice: batched multi-slot decode off, the loaded qwen4_multislot module is missing kernels.\n");
        mod_q4_ms_ = nullptr;
        return;
    }
    // Every pointer-table kernel dereferences device USM allocations loaded from d_ms_tbl_.
    // Declare indirect device access so Level Zero keeps all slot allocations resident across graph replay.
    for (ze_kernel_handle_t k : {k_ms_gdn_core_, k_ms_attn_s1_, k_ms_attn_s1_i8_, k_ms_qkv_rope_,
                                 k_ms_qkv_rope_i8_, k_ms_idx_qk_prep_, k_ms_idx_pool_,
                                 k_ms_idx_score_, k_ms_sparse_s1_, k_ms_sparse_s1_i8_}) {
        ze_check(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                 "zeKernelSetIndirectAccess(ms)");
    }
}

// W8A16 INT8 tier kernels (kernels/qwen4_i8_tiers.cl). Runs once, and only after the weights proved the
// checkpoint ships i8_weight tensors (load_config_and_weights): XeBit3 / XeBit3.6m / XeBit4 checkpoints
// never load or JIT these modules. Decode kernels come from the 128-GRF build, prefill GEMMs from the
// 256-GRF build, matching kernels/build_all.sh.
void Qwen4Engine::load_i8_tier_kernels() {
    if (i8_tiers_loaded_) return;
    mod_i8_tiers_    = l0_.load_module(kernel_dir_, "qwen4_i8_tiers",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");
    mod_i8_tiers128_ = l0_.load_module(kernel_dir_, "qwen4_i8_tiers_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    k_i8_g128_dec_ = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_g128_decode");
    k_i8_row_dec_  = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode");
    k_i8_row_dec_nosplit_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode_nosplit");
    k_i8_row_dec_pf_      = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode_pf");
    k_i8_moe_dec_  = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_moe_decode");
    k_i8_silu_had_ = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_silu_mul_had128");
    k_i8_silu_had_actq8_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_silu_mul_had128_actq8");
    k_silu_mul_fwht128_actq_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_silu_mul_fwht128_actq");
    k_i8_silu_had_row_dec_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_silu_had128_row_decode");
    k_i8_lmh_row_          = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_lm_head_row_w8a16");
    k_hc_down_w8a16_dec_sk_= l0_.get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_dec_sk");
    k_hc_up_w8a16_dec_f_   = l0_.get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_f");
    k_hc_down_w8a16_dec_sk4_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_dec_sk4");
    k_hc_down_sk4_reduce_    = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_sk4_reduce");
    k_hc_up_w8a16_dec_fast_  = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_fast");
    k_hc_up_w8a16_dec_fast_sk4_m1_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_fast_sk4_m1");
    k_hc_up_w8a16_dec_fast_sk4_m8_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_fast_sk4_m8");
    k_hc_down_w8a16_dec_sk4_m16_   = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_dec_sk4_m16");
    k_hc_up_w8a16_dec_fast_sk4_m16_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_fast_sk4_m16");
    k_hc_down_w8a16_dec_sk8_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_dec_sk8");
    k_hc_up_w8a16_dec_f_sk8_m1_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_f_sk8_m1");
    k_hc_down_sk8_reduce_    = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_sk8_reduce");
    k_hc_down_w8a16_pre_     = l0_.get_kernel(mod_i8_tiers_,    "qwen4_hc_down_w8a16_pre");
    k_hc_down_w8a16_pre_v2_  = l0_.try_get_kernel(mod_i8_tiers_, "qwen4_hc_down_w8a16_pre_v2");
    k_hc_down_w8a16_pre_n64_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_pre_n64");
    k_hc_down_w8a16_pre_s16_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_pre_s16");
    k_hc_up_w8a16_pre_       = l0_.get_kernel(mod_i8_tiers_,    "qwen4_hc_up_w8a16_pre");
    k_hc_up_w8a16_pre_v2_    = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_pre_v2");
    k_hc_up_w8a16_pre_v3_    = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_pre_v3");
    k_hc_norm_q8_pre_      = l0_.try_get_kernel(mod_i8_tiers_, "qwen4_hc_norm_actq8_pre");
    k_hc_down_w8a8_pre_    = l0_.try_get_kernel(mod_i8_tiers_, "qwen4_hc_down_w8a8_pre");
    k_hc_up_w8a8_pre_      = l0_.try_get_kernel(mod_i8_tiers_, "qwen4_hc_up_w8a8_pre");
    k_i8_g128_pre_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_g128_prefill");
    k_i8_row_pre_      = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_row_prefill");
    k_i8_row_w8a8_pre_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_row_w8a8_prefill");
    k_actq8_rows_      = l0_.get_kernel(mod_q4_128_,      "qwen4_actq8_rows");
    k_i8_moe_pre_      = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_moe_prefill");
    k_i8_moe_pre_t128_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_moe_prefill_tile128");
    i8_tiers_loaded_ = true;
    if (tp_rank_ == 0) {
        std::fprintf(stderr, "[Qwen4] W8A16 INT8 tier kernels loaded (qwen4_i8_tiers: decode128 + 256-GRF prefill; %s)\n",
                     has_i8_had128_ ? "int8_had128 activation rotation on" : "int8_g128 only");
    }
}

void Qwen4Engine::load_config_and_weights(const std::string& model_dir, const std::string& ngram_path, const SafetensorsStore* shared_st) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string cfg_txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(cfg_txt);
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    // W8A16 INT8 tier declarations for the .i8_weight modules (src/qwen4_i8_tiers.hpp). Empty for every
    // XeBit3 / XeBit3.6m / XeBit4 checkpoint, where no loader ever consults it.
    const i8tiers::I8TierTable i8tab = i8tiers::I8TierTable::from_config(
        root.has("quantization_config") ? root.at("quantization_config") : JsonVal());

    cfg_.hidden_size = (int)tc.at("hidden_size").as_int();
    cfg_.hc_count = tc.has("hc_count") ? (int)tc.at("hc_count").as_int() : 4;
    cfg_.hc_lowrank = tc.has("hc_lowrank") ? (int)tc.at("hc_lowrank").as_int() : 256;
    cfg_.num_layers = (int)tc.at("num_hidden_layers").as_int();
    if (layer_end_ < 0) layer_end_ = cfg_.num_layers;
    if (layer_begin_ < 0 || layer_begin_ >= layer_end_ || layer_end_ > cfg_.num_layers) {
        throw std::runtime_error("Fail-closed: pipeline stage layers [" + std::to_string(layer_begin_) + ", " + std::to_string(layer_end_) +
                                 ") outside 0.." + std::to_string(cfg_.num_layers));
    }
    cfg_.num_heads = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim = (int)tc.at("head_dim").as_int();
    cfg_.vocab_size = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps = (float)tc.at("rms_norm_eps").as_double();
    const Q4MlpGeometry mlp = q4_parse_mlp_geometry(tc);
    cfg_.num_experts = mlp.num_experts;
    cfg_.top_k = mlp.top_k;
    cfg_.moe_intermediate_size = mlp.expert_intermediate;
    cfg_.shared_expert_intermediate_size = mlp.shared_intermediate;
    if (mlp.dense() && moe_opt_.enabled) {
        throw std::runtime_error("--moe-cache-slots / --moe-host-gb need routed experts; this checkpoint has a dense MLP");
    }
    cfg_.gdn_num_k_heads = tc.has("linear_num_key_heads") ? (int)tc.at("linear_num_key_heads").as_int() : 16;
    cfg_.gdn_k_head_dim = tc.has("linear_key_head_dim") ? (int)tc.at("linear_key_head_dim").as_int() : 128;
    cfg_.gdn_num_v_heads = tc.has("linear_num_value_heads") ? (int)tc.at("linear_num_value_heads").as_int() : 32;
    cfg_.gdn_v_head_dim = tc.has("linear_value_head_dim") ? (int)tc.at("linear_value_head_dim").as_int() : 128;
    cfg_.gdn_conv_kernel = tc.has("linear_conv_kernel_dim") ? (int)tc.at("linear_conv_kernel_dim").as_int() : 4;
    cfg_.indexer_n_heads = tc.has("indexer_n_heads") ? (int)tc.at("indexer_n_heads").as_int() : 4;
    cfg_.indexer_kv_heads = tc.has("indexer_kv_heads") ? (int)tc.at("indexer_kv_heads").as_int() : 1;
    cfg_.indexer_head_dim = tc.has("indexer_head_dim") ? (int)tc.at("indexer_head_dim").as_int() : 128;
    cfg_.indexer_budget = tc.has("indexer_budget") ? (int)tc.at("indexer_budget").as_int() : 2048;
    cfg_.indexer_compress_ratio = tc.has("indexer_compress_ratio") ? (int)tc.at("indexer_compress_ratio").as_int() : 4;
    cfg_.ple_embed_dim = tc.has("ple_embed_dim") ? (int)tc.at("ple_embed_dim").as_int() : 2048;
    cfg_.ple_conv_kernel = tc.has("ple_conv_kernel_size") ? (int)tc.at("ple_conv_kernel_size").as_int() : 4;
    if (tc.has("ple_layer_ids") && !tc.at("ple_layer_ids").arr.empty()) {
        // Config ids are 1-based ([2] -> layer 1, the checkpoint's `layers.1.ple.*`). Exactly one PLE layer is supported.
        if (tc.at("ple_layer_ids").arr.size() != 1) throw std::runtime_error("Fail-closed: ple_layer_ids has " + std::to_string(tc.at("ple_layer_ids").arr.size()) + " entries; the engine holds one PLE layer");
        cfg_.ple_layer_idx = (int)tc.at("ple_layer_ids").arr[0].as_int() - 1;
        if (cfg_.ple_layer_idx < 0 || cfg_.ple_layer_idx >= cfg_.num_layers) throw std::runtime_error("Fail-closed: ple_layer_ids " + std::to_string(cfg_.ple_layer_idx + 1) + " outside 1.." + std::to_string(cfg_.num_layers));
    }
    cfg_.ngram_size = tc.has("ngram_size") ? (int)tc.at("ngram_size").as_int() : 3;
    cfg_.heads_per_ngram = tc.has("heads_per_ngram") ? (int)tc.at("heads_per_ngram").as_int() : 8;
    const double prf = tc.has("partial_rotary_factor") ? tc.at("partial_rotary_factor").as_double(0.25) : 0.25;
    cfg_.rotary_dim = std::max(1, (int)std::lround(cfg_.head_dim * prf));
    if (tc.has("rope_parameters") && tc.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = tc.at("rope_parameters").at("rope_theta").as_double();
    }
    if (tc.has("eos_token_id")) {
        const auto& ev = tc.at("eos_token_id");
        cfg_.eos_token_id = (ev.type == JsonVal::Array) ? (int)ev.arr[0].as_int() : (int)ev.as_int();
    }
    if (root.has("quantization_config") && root.at("quantization_config").has("had_seed")) {
        cfg_.had_seed = (uint64_t)root.at("quantization_config").at("had_seed").as_int();
    }
    cfg_.is_linear.resize(cfg_.num_layers, false);
    const auto& lts = tc.at("layer_types").arr;
    for (int i = 0; i < cfg_.num_layers; ++i) cfg_.is_linear[i] = (lts[i].as_str() == "linear_attention");

    // The host is dimension-parameterized, but several OpenCL kernels still carry Qwen4-35B-A3B
    // specializations. Reject an unsupported geometry before touching weights, itemizing every missing
    // kernel contract instead of letting a hard-coded kernel silently read the wrong stride.
    {
        std::vector<std::string> bad;
        // hidden_size: ported. The fused HC paths (comb_norm_inj uint4 kernel at H/8 threads, BF16 3-kernel, W8A16
        // decode and prefill) and the generic HC chain take H / 4H as runtime values for H % 128 == 0, H <= 4096 and are
        // run on silicon at H = 2560 (tests/test_qwen38_kernels_gpu.cpp). The MTP pre-FC norms are strided 256-thread
        // loops over a runtime H (source-checked, not run on silicon). Still specialised to H = 2048: the W8A8 /
        // VNNI-q8 HC family (opt-in XE_LEGACY_W8A8_HC / XE_HC_FAST: other widths take the generic chain) and the TP
        // fused HC all-reduce (rejected below).
        if ((cfg_.hidden_size & 127) != 0 || cfg_.hidden_size > 4096) bad.push_back("hidden_size % 128 != 0 or > 4096: the fused HC combine runs H/8 threads, the HC and FWHT128 kernels need 128-wide blocks");
        if (cfg_.hidden_size != 2048 && tp_size_ > 1) bad.push_back("hidden_size != 2048 with --tp > 1: the TP fused HC all-reduce (qwen4_hc_comb_norm_actq8_inj_ar_bf16) and its peer buffers are specialised to H = 2048");
        if (cfg_.hc_count != 4) bad.push_back("hc_count != 4: needs hc_count-parameterized Hyper-Connection kernels");
        if (cfg_.head_dim != 256) bad.push_back("head_dim != 256: needs a non-d256 QSA attention kernel specialization");
        if (cfg_.gdn_k_head_dim != 128) bad.push_back("linear_key_head_dim != 128: needs a non-Dk128 GDN recurrence specialization");
        if (cfg_.gdn_v_head_dim != 128) bad.push_back("linear_value_head_dim != 128: needs a non-Dv128 GDN recurrence specialization");
        // E / top_k: ported (qwen4_router_topk_from_logits_gen for E <= 512 / top_k <= 16, E+1-bucket SLM
        // histogram, top_k-parameterized down-reduce / reduce-add / INT8 decode kernels, and the M = 2..8
        // grouped-verify family with a runtime top_k and group-table stride).
        for (auto& e : q4_mlp_geometry_errors(mlp, tp_size_)) bad.push_back(std::move(e));
        if (cfg_.indexer_n_heads != 4 || cfg_.indexer_kv_heads != 1 || cfg_.indexer_head_dim != 128) bad.push_back("QSA indexer geometry != 4 query heads / 1 KV head / dim 128: indexer kernels hardcode those strides");
        if (cfg_.rotary_dim != 64) bad.push_back("rotary_dim != 64: RoPE kernels assume 32 inverse-frequency pairs");
        // hc_lowrank: 256 (Qwen4-35B-A3B) and 320 (Flash-Next). The BF16 up_mix_fused and the W8A16 up decode/prefill kernels take
        // K_lr at launch (32 or 40 uint4 chunks, 8 or 10 VNNI tiles); the down kernels and the generic chain already took N at launch.
        if (cfg_.hc_lowrank != 256 && cfg_.hc_lowrank != 320) bad.push_back("hc_lowrank not in {256, 320}: the HC up-projection kernels are qualified for K_lr = 256 and 320 only");
        if (cfg_.gdn_conv_kernel != 4) bad.push_back("linear_conv_kernel_dim != 4: GDN convolution kernels assume kernel width 4");
        if (cfg_.ple_conv_kernel != 4) bad.push_back("ple_conv_kernel_size != 4: PLE convolution kernels assume kernel width 4");
        if (!cfg_.qsa_index().kernels_support()) bad.push_back("QSA indexer compression/budget != 4x/2048: pooling and topk512 kernels assume those constants");
        // PLE: key/value projections are BF16 GEMVs with K = ple_embed_dim (gemv_s8: K % 128 == 0, any N) and an M > 8 GEMM
        // (K % 32 == 0); the gate/norm/conv kernels run on H and 4H only. ple_embed_dim 2048 and 2560 run on silicon in
        // tests/test_qwen38_kernels_gpu.cpp.
        if ((cfg_.ple_embed_dim & 127) != 0 || cfg_.ple_embed_dim > 4096) bad.push_back("ple_embed_dim % 128 != 0 or > 4096: the PLE key/value BF16 GEMV needs K % 128 == 0");
        if (cfg_.ple_conv_kernel != 4) bad.push_back("ple_conv_kernel_size != 4: qwen4_ple_dilated_conv_add_bf16 is a 4-tap, dilation-3 kernel");
        if (!bad.empty()) {
            std::string msg = "Fail-closed: Qwen4 checkpoint geometry exceeds the compiled kernel specializations:";
            for (const auto& b : bad) msg += "\n  - " + b;
            msg += "\nPort and recompile the missing 0-spill kernels for this geometry before serving this checkpoint.";
            throw std::runtime_error(msg);
        }
    }
    // The routed-expert cache plans P = M * top_k <= 64 decode pairs (MoeDecodePlan::kMaxPairs): cap the decode batch to fit.
    if (moe_opt_.enabled && max_decode_batch_ * cfg_.top_k > MoeDecodePlan::kMaxPairs)
        max_decode_batch_ = std::max(1, MoeDecodePlan::kMaxPairs / cfg_.top_k);
    step_decode_rows_ = max_decode_batch_;
    if (tp_size_ < 1 || tp_rank_ < 0 || tp_rank_ >= tp_size_ ||
        (cfg_.gdn_num_k_heads % tp_size_) != 0 || (cfg_.gdn_num_v_heads % tp_size_) != 0 ||
        (cfg_.num_heads % tp_size_) != 0 || (cfg_.moe_intermediate_size % (tp_size_ * 128)) != 0) {
        throw std::runtime_error("Fail-closed: --tp " + std::to_string(tp_size_) +
                                 " must divide GDN heads (16/32), Q heads (16), and MoE I/128 (4) -> supported: 1, 2, 4");
    }
    gdn_hk_local_  = cfg_.gdn_num_k_heads / tp_size_;
    gdn_hv_local_  = cfg_.gdn_num_v_heads / tp_size_;
    qsa_hq_local_  = cfg_.num_heads / tp_size_;
    qsa_hkv_local_ = std::max(1, cfg_.num_kv_heads / tp_size_);
    moe_i_local_   = cfg_.moe_intermediate_size / tp_size_;
    shared_i_local_ = cfg_.shared_expert_intermediate_size / tp_size_;
    {
        int chunk_v = ((cfg_.vocab_size + tp_size_ - 1) / tp_size_ + 127) & ~127;
        vocab_start_ = std::min(tp_rank_ * chunk_v, cfg_.vocab_size);
        vocab_local_ = std::min(chunk_v, cfg_.vocab_size - vocab_start_);
    }

    // With --moe-cache-slots the routed experts load after the arena is sized (init_moe_cache), so the store stays open.
    SafetensorsStore local_st;
    if (moe_opt_.enabled && shared_st == nullptr) {
        moe_owned_store_ = std::make_unique<SafetensorsStore>();
        moe_owned_store_->open_dir(model_dir);
    } else if (shared_st == nullptr) {
        local_st.open_dir(model_dir);
    }
    const SafetensorsStore& st = shared_st ? *shared_st : (moe_owned_store_ ? *moe_owned_store_ : local_st);
    if (moe_opt_.enabled) moe_store_ = &st;
    SafetensorsStore::H2DStream weight_stream(l0_);

    // Load host-resident flat N-gram PLE table (auto-discover if path omitted)
    std::string ng_p = ngram_path;
    if (ng_p.empty()) {
        // head_dim-160 (Flash-Next) names first: no 128-wide table can share them. The geometry check against config.json
        // rejects a table of the wrong width, so a stale 128-wide file next to a Flash-Next checkpoint fails closed.
        for (const char* cand : {"ngram_lm4_row160.bin", "ngram_int8_row160.bin", "ngram_lm4.bin",
                                 "ngram_int8_row128.bin", "ngram_lm4_row128.bin", "ngram_bf16.bin", "ngram_int4_had128.bin"}) {
            std::string full = model_dir + "/" + cand;
            std::ifstream tf(full);
            if (tf.good()) { ng_p = full; break; }
        }
    }
    if (ng_p.empty()) {
        throw std::runtime_error("Fail-closed: no host N-gram table found in " + model_dir +
                                 " (pass --ngram-table <path>)");
    }
    if (tp_rank_ == 0 && pp_front()) {
        // The routed-expert mirror competes with the n-gram table for host RAM. The experts move MBs per miss, the table moves
        // 130 B rows (and runs from NVMe on 8-16 GB hosts), so with the cache on `auto` keeps the table in RAM only when both fit.
        size_t ngram_ram_reserve = 0;
        if (moe_opt_.enabled) {
            uint64_t routed = 0;
            for (const auto& kv : st.tensors()) {
                if (kv.first.find(".mlp.experts.") != std::string::npos) routed += kv.second.nbytes;
            }
            ngram_ram_reserve = (size_t)(routed + (4ULL << 30));
        }
        ngram_table_.load(ng_p, /*require_mlock=*/true, "", 256, ngram_ram_reserve);
        Qwen4NgramTable::check_geometry(ngram_table_.num_heads, ngram_table_.heads_per_ngram, ngram_table_.head_dim,
                                        cfg_.ple_embed_dim, cfg_.heads_per_ngram, cfg_.ngram_size);
    } else {
        ngram_table_.format = Qwen4NgramTable::peek_format(ng_p);
        const auto geo = Qwen4NgramTable::peek_geometry(ng_p);
        Qwen4NgramTable::check_geometry(geo.num_heads, geo.heads_per_ngram, geo.head_dim, cfg_.ple_embed_dim, cfg_.heads_per_ngram, cfg_.ngram_size);
    }

    // Precompute Hadamard signs for every projection-input width the checkpoint can reference.
    // The rotations are block-local (normally 128-wide), so the sign vector itself need not be a
    // power-of-two length: Flash-Next I_moe=640 is five blocks.
    std::set<int> sign_ks{128, 256, 512, cfg_.hidden_size, cfg_.gdn_v_dim(), cfg_.hc_dim(),
                          cfg_.qsa_q_dim(), cfg_.moe_intermediate_size, cfg_.shared_expert_intermediate_size};
    for (int K : sign_ks) {
        if (K <= 0) continue;
        std::string exp_sha;
        if (root.has("quantization_config") && root.at("quantization_config").has("hadamard_sign_sha256")) {
            const auto& shas = root.at("quantization_config").at("hadamard_sign_sha256");
            std::string ks = std::to_string(K);
            if (shas.has(ks) && shas.at(ks).type == JsonVal::String) exp_sha = shas.at(ks).as_str();
        }
        auto s = make_hadamard_signs(K, cfg_.had_seed, exp_sha, /*require_sha256=*/!exp_sha.empty());
        void* ds = l0_.alloc_device(s.size(), 64);
        l0_.h2d(ds, s.data(), s.size());
        l0_.sync(); // Keep loop-local s alive until async DMA upload completes.
        signs_by_k_[K] = ds;
        host_signs_by_k_[K] = std::move(s);
    }

    // RoPE inv_freq for the configured partial rotary width.
    const int rope_half = cfg_.rotary_dim / 2;
    std::vector<float> inv_freq(rope_half);
    for (int i = 0; i < rope_half; ++i) {
        inv_freq[i] = (float)(1.0 / std::pow(cfg_.rope_theta, (double)(2 * i) / (double)cfg_.rotary_dim));
    }
    d_inv_freq_ = l0_.alloc_device((size_t)rope_half * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_freq.data(), (size_t)rope_half * sizeof(float));
    l0_.sync(); // Keep inv_freq alive until async DMA upload completes.
    d_dummy_ = l0_.alloc_device(64, 64);

    // Host-resident embed_tokens [vocab_size, 2048] BF16 (Rank 0 only in TP mode, first stage only in PP mode!)
    if (tp_rank_ == 0 && pp_front()) {
        const auto& emb_tv = st.get("model.language_model.embed_tokens.weight");
        if (emb_tv.dtype != "BF16" || emb_tv.nbytes != (size_t)cfg_.vocab_size * cfg_.hidden_size * 2) {
            throw std::runtime_error("Fail-closed embed_tokens shape/dtype mismatch");
        }
        h_embed_tokens_.resize((size_t)cfg_.vocab_size * cfg_.hidden_size);
        st.read_tensor(emb_tv, h_embed_tokens_.data());
    }

    use_int8_hc_  = !env_flag_on("XE_BF16_HC");
    use_w8a16_hc_ = use_int8_hc_ && !env_flag_on("XE_LEGACY_W8A8_HC");
    if (use_w8a16_hc_) i8_tiers_needed_ = true;
    // Measured on 1x and 2x B70 (bmg_g31): qwen4_i8_row_decode_pf (higher GRF) and sk4_m8 (SLM barrier)
    // regressed decode/verify vs nosplit+row_decode and sk4_reduce+dec_fast; keep both opt-in via env flags.
    no_hc_sk4_m8_ = !(std::getenv("XE_HC_SK4_M8") != nullptr && std::atoi(std::getenv("XE_HC_SK4_M8")) != 0);
    if (std::getenv("XE_NO_HC_SK4_M8") != nullptr && std::atoi(std::getenv("XE_NO_HC_SK4_M8")) != 0) {
        no_hc_sk4_m8_ = true;
    }
    const bool opt_in_i8_pf = (std::getenv("XE_I8_DEC_PF") != nullptr && std::atoi(std::getenv("XE_I8_DEC_PF")) != 0) ||
                              (std::getenv("XE_I8_DEC_KS") != nullptr);
    if (!opt_in_i8_pf ||
        (std::getenv("XE_NO_I8_DEC_PF") != nullptr && std::atoi(std::getenv("XE_NO_I8_DEC_PF")) != 0)) {
        i8_dec_ks_ = 0;
    } else if (const char* ks = std::getenv("XE_I8_DEC_KS")) {
        i8_dec_ks_ = std::atoi(ks);
        if (i8_dec_ks_ != 2 && i8_dec_ks_ != 4 && i8_dec_ks_ != 8) {
            throw std::runtime_error("Fail-closed: XE_I8_DEC_KS must be 2, 4 or 8 (got '" + std::string(ks) + "')");
        }
    }
    if (const char* pd = std::getenv("XE_I8_DEC_PFD")) {
        char* end = nullptr;
        const long v = std::strtol(pd, &end, 10);
        if (end == pd || *end != '\0' || v < 0 || v > 16) {
            throw std::runtime_error("Fail-closed: XE_I8_DEC_PFD must be an integer in 0..16 (got '" + std::string(pd) + "')");
        }
        i8_dec_pfd_ = (int)v;
    }
    // XE_HC_W8A8=1: opt-in INT8-activation prefill HC (decode keeps W8A16).
    use_hc_w8a8_pre_ = use_w8a16_hc_ && env_flag_on("XE_HC_W8A8");
    use_int8_lmh_ = !env_flag_on("XE_BF16_LMH");
    if (const char* dv = std::getenv("XE_DRAFT_VOCAB")) {
        int v = std::atoi(dv);
        draft_vocab_n_ = (v > 0 && v < cfg_.vocab_size) ? v : cfg_.vocab_size;
    } else {
        draft_vocab_n_ = std::min(32768, cfg_.vocab_size);
    }

    // Vocab-Parallel target lm_head on GPU (Rank r holds [vocab_start_ .. vocab_start_ + vocab_local_)); last PP stage only
    if (!pp_back()) {
        // no lm_head on this stage
    } else if (use_int8_lmh_) {
        auto lmi = load_bf16_as_int8_linear_slice(l0_, st, "lm_head.weight", cfg_.hidden_size, vocab_start_, vocab_local_);
        lm_head_i8_w_  = lmi.q_pack;
        lm_head_i8_sc_ = lmi.d_row;
        if (!env_flag_on("XE_LEGACY_W8A8_LMH")) i8_tiers_needed_ = true;
    } else {
        lm_head_bf16_ = upload_bf16_row_slices(l0_, st, {{"lm_head.weight", vocab_start_, vocab_local_}}, cfg_.hidden_size);
    }

    // Lossless Slim XeBit4 shadow draft lm_head (Rank 0 only in TP mode -> 0 exchanges during draft!)
    const bool no_mtp = env_flag_on("XE_NO_MTP");
    if (!no_mtp && tp_rank_ == 0 && !pp_stage() && st.has("lm_head_draft.q_pack")) {
        if (draft_vocab_n_ < cfg_.vocab_size) {
            lm_head_draft_ = load_q4_linear_sliced(l0_, st, "lm_head_draft", cfg_.hidden_size, cfg_.vocab_size, draft_vocab_n_);
        } else {
            lm_head_draft_ = load_q4_linear(l0_, st, {"lm_head_draft"}, cfg_.hidden_size, cfg_.vocab_size, i8tab, &weight_stream);
        }
        has_shadow_lm_head_ = true;
    }

    const int hc_dim = cfg_.hc_dim();
    const int hc_lr = cfg_.hc_lowrank;
    const int ple_dim = cfg_.ple_embed_dim;
    const int gdn_k_dim = cfg_.gdn_k_dim();
    const int gdn_v_dim = cfg_.gdn_v_dim();
    const int gdn_qkv_dim = cfg_.gdn_qkv_dim();
    const int gdn_qkvz_dim = cfg_.gdn_qkvz_dim();
    const int gdn_ab_dim = cfg_.gdn_ab_dim();
    const int qsa_q_dim = cfg_.qsa_q_dim();
    const int qsa_qkvg_dim = cfg_.qsa_qkvg_dim();
    const int idx_qk_dim = cfg_.idx_qk_dim();
    const int E = cfg_.num_experts;
    const int I_moe = cfg_.moe_intermediate_size;
    const int I_sh = cfg_.shared_expert_intermediate_size;
    // Final HC mixer
    if (pp_back()) final_mixer_ = load_hc(l0_, st, "model.language_model.hyper_connection_mixer", hc_dim, hc_lr, false, use_int8_hc_, i8tab, &weight_stream);

    // Large routed tensors stream through two pinned banks; O_DIRECT reads overlap the other bank's H2D.
    std::unique_ptr<MoeLoadStage> moe_load_stage;
    if (!moe_opt_.enabled && tp_size_ == 1) moe_load_stage = std::make_unique<MoeLoadStage>(l0_);

    // 40 Decoder Layers
    layers_.resize(cfg_.num_layers);
    const int H = cfg_.hidden_size;
    for (int l = layer_begin_; l < layer_end_; ++l) {
        if (l > layer_begin_ && tp_size_ == 1) st.drop_pages();
        auto& lw = layers_[l];
        lw.is_linear = cfg_.is_linear[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_hc(l0_, st, lp + ".attn_hyper_connection", hc_dim, hc_lr, true, use_int8_hc_, i8tab, &weight_stream);
        lw.mlp_hc  = load_hc(l0_, st, lp + ".mlp_hyper_connection",  hc_dim, hc_lr, true, use_int8_hc_, i8tab, &weight_stream);

        if (l == cfg_.ple_layer_idx) {
            lw.has_ple = true;
            bool fold_had128 = (ngram_table_.format == Qwen4NgramFormat::INT4_HAD128_ROW128);
            if (fold_had128) {
                lw.ple_key_proj = upload_bf16_folded_had128(l0_, st, lp + ".ple.key_proj.weight",   hc_dim, ple_dim);
                lw.ple_val_proj = upload_bf16_folded_had128(l0_, st, lp + ".ple.value_proj.weight", H, ple_dim);
            } else {
                lw.ple_key_proj = upload_bf16(l0_, st, lp + ".ple.key_proj.weight",   (size_t)hc_dim * ple_dim, &weight_stream);
                lw.ple_val_proj = upload_bf16(l0_, st, lp + ".ple.value_proj.weight", (size_t)H * ple_dim, &weight_stream);
            }
            lw.ple_norm_key   = upload_bf16(l0_, st, lp + ".ple.norm_key.weight",   hc_dim);
            lw.ple_norm_query = upload_bf16(l0_, st, lp + ".ple.norm_query.weight", hc_dim);
            lw.ple_norm_conv  = upload_bf16(l0_, st, lp + ".ple.norm_conv.weight",  hc_dim);
            lw.ple_conv1d_w   = upload_bf16(l0_, st, lp + ".ple.conv1d.weight",     (size_t)hc_dim * cfg_.ple_conv_kernel);
        }

        if (lw.is_linear) {
            if (tp_size_ == 1) {
                lw.in_proj_qkvz = load_q4_linear(l0_, st, {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z"}, H, gdn_qkvz_dim, i8tab, &weight_stream);
                lw.in_proj_ab_w = upload_fused_bf16_rows(l0_, st, {lp + ".linear_attn.in_proj_a.weight", lp + ".linear_attn.in_proj_b.weight"}, H, gdn_ab_dim, &weight_stream);
                lw.gdn_out_proj = load_q4_linear(l0_, st, {lp + ".linear_attn.out_proj"}, gdn_v_dim, H, i8tab, &weight_stream);
                lw.conv1d_w     = upload_bf16(l0_, st, lp + ".linear_attn.conv1d.weight", (size_t)gdn_qkv_dim * cfg_.gdn_conv_kernel);
                lw.A_log        = upload_as_f32(l0_, st, lp + ".linear_attn.A_log", cfg_.gdn_num_v_heads);
                lw.dt_bias      = upload_as_f32(l0_, st, lp + ".linear_attn.dt_bias", cfg_.gdn_num_v_heads);
            } else {
                int qk_loc = gdn_hk_local_ * cfg_.gdn_k_head_dim;
                int vz_loc = gdn_hv_local_ * cfg_.gdn_v_head_dim;
                int q0 = tp_rank_ * qk_loc;
                int k0 = gdn_k_dim + tp_rank_ * qk_loc;
                int v0 = 2 * gdn_k_dim + tp_rank_ * vz_loc;
                int z0 = tp_rank_ * vz_loc;
                lw.in_proj_qkvz = load_q4_linear_col_slices(l0_, st, {
                    {lp + ".linear_attn.in_proj_qkv", q0, qk_loc},
                    {lp + ".linear_attn.in_proj_qkv", k0, qk_loc},
                    {lp + ".linear_attn.in_proj_qkv", v0, vz_loc},
                    {lp + ".linear_attn.in_proj_z",   z0, vz_loc},
                }, H, i8tab);
                lw.in_proj_ab_w = upload_bf16_row_slices(l0_, st, {
                    {lp + ".linear_attn.in_proj_a.weight", tp_rank_ * gdn_hv_local_, gdn_hv_local_},
                    {lp + ".linear_attn.in_proj_b.weight", tp_rank_ * gdn_hv_local_, gdn_hv_local_},
                }, H);
                lw.gdn_out_proj = load_q4_linear_row_slice(l0_, st, lp + ".linear_attn.out_proj", gdn_v_dim, z0, vz_loc, H, i8tab);
                lw.gdn_out_proj.signs = static_cast<char*>(signs_by_k_.at(gdn_v_dim)) + z0;
                lw.conv1d_w     = upload_bf16_row_slices(l0_, st, {
                    {lp + ".linear_attn.conv1d.weight", q0, qk_loc},
                    {lp + ".linear_attn.conv1d.weight", k0, qk_loc},
                    {lp + ".linear_attn.conv1d.weight", v0, vz_loc},
                }, cfg_.gdn_conv_kernel);
                lw.A_log        = upload_as_f32_slice(l0_, st, lp + ".linear_attn.A_log",   tp_rank_ * gdn_hv_local_, gdn_hv_local_);
                lw.dt_bias      = upload_as_f32_slice(l0_, st, lp + ".linear_attn.dt_bias", tp_rank_ * gdn_hv_local_, gdn_hv_local_);
            }
            lw.gdn_norm_w   = upload_bf16(l0_, st, lp + ".linear_attn.norm.weight", cfg_.gdn_v_head_dim);
        } else {
            if (tp_size_ == 1) {
                lw.qkv_gate_proj = load_q4_linear(l0_, st, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, H, qsa_qkvg_dim, i8tab, &weight_stream);
                lw.attn_o_proj   = load_q4_linear(l0_, st, {lp + ".self_attn.o_proj"}, qsa_q_dim, H, i8tab, &weight_stream);
            } else {
                int q_start = tp_rank_ * qsa_hq_local_ * (2 * cfg_.head_dim);
                int q_len   = qsa_hq_local_ * (2 * cfg_.head_dim);
                int kv_head_start = (tp_rank_ * cfg_.num_kv_heads) / tp_size_;
                int kv_start = kv_head_start * cfg_.head_dim;
                int kv_len   = qsa_hkv_local_ * cfg_.head_dim;
                lw.qkv_gate_proj = load_q4_linear_col_slices(l0_, st, {
                    {lp + ".self_attn.q_proj", q_start,  q_len},
                    {lp + ".self_attn.k_proj", kv_start, kv_len},
                    {lp + ".self_attn.v_proj", kv_start, kv_len},
                }, H, i8tab);
                lw.attn_o_proj = load_q4_linear_row_slice(l0_, st, lp + ".self_attn.o_proj",
                                                          qsa_q_dim, tp_rank_ * qsa_hq_local_ * cfg_.head_dim, qsa_hq_local_ * cfg_.head_dim, H, i8tab);
                lw.attn_o_proj.signs = static_cast<char*>(signs_by_k_.at(qsa_q_dim)) + tp_rank_ * qsa_hq_local_ * cfg_.head_dim;
            }
            lw.q_norm        = upload_bf16(l0_, st, lp + ".self_attn.q_norm.weight", cfg_.head_dim);
            lw.k_norm        = upload_bf16(l0_, st, lp + ".self_attn.k_norm.weight", cfg_.head_dim);
            lw.idx_qk_w      = upload_bf16(l0_, st, lp + ".self_attn.indexer.index_qk_proj.weight", (size_t)idx_qk_dim * H);
            lw.idx_q_ln      = upload_bf16(l0_, st, lp + ".self_attn.indexer.q_layernorm.weight", cfg_.indexer_head_dim);
            lw.idx_k_ln      = upload_bf16(l0_, st, lp + ".self_attn.indexer.k_layernorm.weight", cfg_.indexer_head_dim);
        }

        // Dense (E == 0): the whole MLP loads into the shared-expert projections; no router, gate or experts.
        const std::string sh = q4_mlp_proj_prefix(cfg_.mlp(), lp);
        if (E > 0) {
            lw.router_w  = upload_fused_bf16_rows(l0_, st, {lp + ".mlp.gate.weight", lp + ".mlp.shared_expert_gate.weight"}, H, E + 1, &weight_stream);
            lw.sh_gate_w = lw.router_w; // shared-expert gate is fused as row E
        }
        if (tp_size_ == 1) {
            lw.sh_gate_up  = load_q4_linear(l0_, st, {sh + ".gate_proj", sh + ".up_proj"}, H, 2 * I_sh, i8tab, &weight_stream);
            lw.sh_down     = load_q4_linear(l0_, st, {sh + ".down_proj"}, I_sh, H, i8tab, &weight_stream);
        } else {
            lw.sh_gate_up  = load_q4_linear_col_slices(l0_, st, {
                {sh + ".gate_proj", tp_rank_ * shared_i_local_, shared_i_local_},
                {sh + ".up_proj",   tp_rank_ * shared_i_local_, shared_i_local_},
            }, H, i8tab);
            lw.sh_down     = load_q4_linear_row_slice(l0_, st, sh + ".down_proj",
                                                      I_sh, tp_rank_ * shared_i_local_, shared_i_local_, H, i8tab);
            lw.sh_down.signs = static_cast<char*>(signs_by_k_.at(I_sh)) + tp_rank_ * shared_i_local_;
        }
        if (E == 0) {
            // nothing routed
        } else if (moe_opt_.enabled) {
            lw.exp_gate_up = peek_q4_moe_for_cache(st, lp + ".mlp.experts.gate_up_proj", E, H, 2 * I_moe);
            lw.exp_down    = peek_q4_moe_for_cache(st, lp + ".mlp.experts.down_proj",    E, I_moe, H);
        } else {
            lw.exp_gate_up = load_q4_moe_tp(l0_, st, lp + ".mlp.experts.gate_up_proj", E, H, 2 * I_moe, tp_rank_, tp_size_, true, i8tab, moe_load_stage.get());
            lw.exp_down    = load_q4_moe_tp(l0_, st, lp + ".mlp.experts.down_proj",    E, I_moe, H,  tp_rank_, tp_size_, false, i8tab, moe_load_stage.get());
            if (tp_size_ > 1) lw.exp_down.signs = static_cast<char*>(signs_by_k_.at(I_moe)) + tp_rank_ * moe_i_local_;
        }
    }

    // Runtime PEFT LoRA (--lora / XE_LORA): exact FP32 q_proj/v_proj adapters on full-attention QSA layers.
    // Fail closed on any malformed adapter; never silently ignored. Single-GPU only for now (CLI gates --tp/--pp).
    const char* lora_env = std::getenv("XE_LORA");
    if (lora_env && lora_env[0] != '\0') {
        if (tp_size_ != 1 || layer_begin_ != 0 || layer_end_ != cfg_.num_layers) {
            throw std::runtime_error("Fail-closed: --lora is supported on a single GPU only (no --tp/--pp layer sharding)");
        }
        float lora_user_scale = 1.0f;
        if (const char* ls_env = std::getenv("XE_LORA_SCALE"); ls_env && ls_env[0] != '\0') {
            char* end = nullptr;
            lora_user_scale = std::strtof(ls_env, &end);
            if (end == ls_env || *end != '\0' || !std::isfinite(lora_user_scale)) {
                throw std::runtime_error("Fail-closed: --lora-scale must be a finite float (got '" + std::string(ls_env) + "')");
            }
        }
        Qwen4LoraModelSpec lspec;
        lspec.hidden_size  = cfg_.hidden_size;
        lspec.num_layers   = cfg_.num_layers;
        lspec.num_heads    = cfg_.num_heads;
        lspec.num_kv_heads = cfg_.num_kv_heads;
        lspec.head_dim     = cfg_.head_dim;
        lspec.gdn_num_k_heads = cfg_.gdn_num_k_heads;
        lspec.gdn_k_head_dim  = cfg_.gdn_k_head_dim;
        lspec.gdn_num_v_heads = cfg_.gdn_num_v_heads;
        lspec.gdn_v_head_dim  = cfg_.gdn_v_head_dim;
        lspec.shared_expert_intermediate_size = cfg_.shared_expert_intermediate_size;
        lspec.is_linear    = cfg_.is_linear;
        lspec.vocab_size   = cfg_.vocab_size;
        if (k_lora_a_proj_ == nullptr || k_lora_b_add_ == nullptr) {
            throw std::runtime_error("Fail-closed: --lora needs the q4_lora_* kernels in qwen4_ops; rebuild the kernel pack with kernels/build_all.sh");
        }
        const Qwen4LoraAdapter adapter = load_qwen4_lora_adapter(lora_env, lspec, lora_user_scale);
        int n_qsa = 0, n_gdn = 0, n_shared = 0;
        for (const auto& proj : adapter.projections) {
            auto& lw = layers_[proj.layer];
            auto upload_f32 = [&](const std::vector<float>& host) -> void* {
                void* dev = l0_.alloc_device(host.size() * sizeof(float), 64);
                l0_.h2d(dev, host.data(), host.size() * sizeof(float));
                l0_.sync();
                return dev;
            };
            void* dev_a = upload_f32(proj.a);
            void* dev_b = upload_f32(proj.b);
            Q4LoraDevProj& slot = lw.lora[(size_t)qwen4_lora_module_index(proj.module)];
            if (slot.rank != 0) {
                throw std::runtime_error("Fail-closed: duplicate LoRA " + std::string(qwen4_lora_module_name(proj.module)) +
                                         " on layer " + std::to_string(proj.layer));
            }
            slot.a = dev_a;
            slot.b = dev_b;
            slot.rank = proj.rank;
            slot.in_dim = proj.in_dim;
            slot.out_dim = proj.out_dim;
            lw.lora_scale = adapter.scale;
            if (qwen4_lora_module_is_qsa(proj.module)) ++n_qsa;
            else if (qwen4_lora_module_is_gdn(proj.module)) ++n_gdn;
            else ++n_shared;
        }
        if (adapter.has_lm_head) {
            if (k_lora_lmh_add_ == nullptr) {
                throw std::runtime_error("Fail-closed: --lora with an lm_head adapter needs the q4_lora_lmhead_add_f32 kernel in qwen4_ops; rebuild the kernel pack with kernels/build_all.sh");
            }
            if (vocab_local_ != cfg_.vocab_size || adapter.lm_head.out_dim != vocab_local_ || adapter.lm_head.in_dim != cfg_.hidden_size) {
                throw std::runtime_error("Fail-closed: lm_head LoRA needs the full-vocabulary head (no vocab-parallel shard)");
            }
            // BT [rank, V]: the lanes of a work-group read consecutive vocab rows for one rank index.
            const std::vector<float> bt = qwen4_lora_transpose_b(adapter.lm_head.b, adapter.lm_head.out_dim, adapter.lm_head.rank);
            auto upload_f32 = [&](const std::vector<float>& host) -> void* {
                void* dev = l0_.alloc_device(host.size() * sizeof(float), 64);
                l0_.h2d(dev, host.data(), host.size() * sizeof(float));
                l0_.sync();
                return dev;
            };
            lm_lora_a_  = upload_f32(adapter.lm_head.a);
            lm_lora_bt_ = upload_f32(bt);
            lm_lora_rank_ = adapter.lm_head.rank;
            lm_lora_scale_ = adapter.scale;
        }
        has_lora_ = true;
        std::fprintf(stderr, "[lora] loaded %s: r=%d alpha=%.4g scale=%.6g, %d QSA + %d GDN + %d shared-expert projection(s)%s, %zu params (%.1f KiB FP32)\n",
                     lora_env, adapter.rank, adapter.lora_alpha, (double)adapter.scale, n_qsa, n_gdn, n_shared,
                     adapter.has_lm_head ? " + lm_head" : "",
                     adapter.param_count(), (double)adapter.param_count() * 4.0 / 1024.0);
    }

    // Native MTP layer (Rank 0 only in TP mode -> 0 exchanges during draft!)
    // MTP needs the embedding (first stage) and the pre-mixer residual (last stage): not supported across a pipeline.
    SafetensorsStore mtp_override_st;
    const SafetensorsStore* mtp_src = &st;
    const char* mtp_weights_env = std::getenv("XE_MTP_WEIGHTS");
    if (!no_mtp && !pp_stage() && mtp_weights_env && mtp_weights_env[0] != '\0') {
        mtp_override_st.open_file(mtp_weights_env);
        if (mtp_override_st.num_tensors() == 0) {
            throw std::runtime_error("MTP weights override file is empty: " + std::string(mtp_weights_env));
        }
        for (const auto& kv : mtp_override_st.tensors()) {
            if (kv.first.rfind("mtp.", 0) != 0) {
                throw std::runtime_error("MTP weights override contains non-MTP tensor '" + kv.first + "'");
            }
        }
        if (!mtp_override_st.has("mtp.pre_fc_norm_embedding.weight")) {
            throw std::runtime_error("MTP weights override missing mtp.pre_fc_norm_embedding.weight: " + std::string(mtp_weights_env));
        }
        mtp_src = &mtp_override_st;
        if (tp_rank_ == 0) {
            std::fprintf(stderr, "[Qwen4-MTP] Loaded MTP weights override from %s (%zu tensors)\n",
                         mtp_weights_env, mtp_override_st.num_tensors());
        }
    }
    if (!no_mtp && !pp_stage() && mtp_src->has("mtp.pre_fc_norm_embedding.weight")) {
        cfg_.has_mtp = true;
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        const SafetensorsStore& mst = *mtp_src;
        mtp_pre_emb_norm_ = upload_bf16(l0_, mst, "mtp.pre_fc_norm_embedding.weight", H);
        mtp_pre_hid_norm_ = upload_bf16(l0_, mst, "mtp.pre_fc_norm_hidden.weight", hc_dim);
        mtp_fc_emb_       = load_q4_linear(l0_, mst, {"mtp.fc_embedding"}, H, H, i8tab, &weight_stream);
        mtp_fc_hid_       = load_q4_linear(l0_, mst, {"mtp.fc_hidden"}, H, H, i8tab, &weight_stream);
        mtp_mixer_        = load_hc(l0_, mst, "mtp.hyper_connection_mixer", hc_dim, hc_lr, false, use_int8_hc_, i8tab, &weight_stream);

        std::string mp = "mtp.layers.0";
        mtp_layer_.is_linear     = false;
        mtp_layer_.attn_hc       = load_hc(l0_, mst, mp + ".attn_hyper_connection", hc_dim, hc_lr, true, use_int8_hc_, i8tab, &weight_stream);
        mtp_layer_.mlp_hc        = load_hc(l0_, mst, mp + ".mlp_hyper_connection",  hc_dim, hc_lr, true, use_int8_hc_, i8tab, &weight_stream);
        mtp_layer_.qkv_gate_proj = load_q4_linear(l0_, mst, {mp + ".self_attn.q_proj", mp + ".self_attn.k_proj", mp + ".self_attn.v_proj"}, H, qsa_qkvg_dim, i8tab, &weight_stream);
        mtp_layer_.attn_o_proj   = load_q4_linear(l0_, mst, {mp + ".self_attn.o_proj"}, qsa_q_dim, H, i8tab, &weight_stream);
        mtp_layer_.q_norm        = upload_bf16(l0_, mst, mp + ".self_attn.q_norm.weight", cfg_.head_dim);
        mtp_layer_.k_norm        = upload_bf16(l0_, mst, mp + ".self_attn.k_norm.weight", cfg_.head_dim);
        mtp_layer_.idx_qk_w      = upload_bf16(l0_, mst, mp + ".self_attn.indexer.index_qk_proj.weight", (size_t)idx_qk_dim * H);
        mtp_layer_.idx_q_ln      = upload_bf16(l0_, mst, mp + ".self_attn.indexer.q_layernorm.weight", cfg_.indexer_head_dim);
        mtp_layer_.idx_k_ln      = upload_bf16(l0_, mst, mp + ".self_attn.indexer.k_layernorm.weight", cfg_.indexer_head_dim);
        const std::string msh = q4_mlp_proj_prefix(cfg_.mlp(), mp);
        mtp_layer_.sh_gate_up    = load_q4_linear(l0_, mst, {msh + ".gate_proj", msh + ".up_proj"}, H, 2 * I_sh, i8tab, &weight_stream);
        mtp_layer_.sh_down       = load_q4_linear(l0_, mst, {msh + ".down_proj"}, I_sh, H, i8tab, &weight_stream);
        if (E > 0) {
            mtp_layer_.router_w    = upload_fused_bf16_rows(l0_, mst, {mp + ".mlp.gate.weight", mp + ".mlp.shared_expert_gate.weight"}, H, E + 1, &weight_stream);
            mtp_layer_.sh_gate_w   = mtp_layer_.router_w; // shared-expert gate is fused as row E
            mtp_layer_.exp_gate_up = load_q4_moe(l0_, mst, mp + ".mlp.experts.gate_up_proj", E, H, 2 * I_moe, i8tab, moe_load_stage.get());
            mtp_layer_.exp_down    = load_q4_moe(l0_, mst, mp + ".mlp.experts.down_proj",    E, I_moe, H, i8tab, moe_load_stage.get());
        }
    }

    // W8A16 INT8 tier kernels load after this function (constructor) and only if a tensor above needed them.
    {
        const auto note_lin = [this](const Q4Linear& l) {
            if (!q4_is_i8_tier(l)) return;
            i8_tiers_needed_ = true;
            if (l.had_block != 0) has_i8_had128_ = true;
        };
        const auto note_moe = [this](const Q4MoE& m) { if (q4_is_i8_tier(m)) i8_tiers_needed_ = true; };
        const auto note_layer = [&](const Q4LayerWeights& lw) {
            note_lin(lw.attn_hc.down_proj); note_lin(lw.attn_hc.up_proj);
            note_lin(lw.mlp_hc.down_proj);  note_lin(lw.mlp_hc.up_proj);
            note_lin(lw.in_proj_qkvz); note_lin(lw.gdn_out_proj);
            note_lin(lw.qkv_gate_proj); note_lin(lw.attn_o_proj);
            note_lin(lw.sh_gate_up); note_lin(lw.sh_down);
            note_moe(lw.exp_gate_up); note_moe(lw.exp_down);
        };
        for (const auto& lw : layers_) note_layer(lw);
        note_layer(mtp_layer_);
        note_lin(mtp_fc_emb_); note_lin(mtp_fc_hid_);
        note_lin(final_mixer_.down_proj); note_lin(final_mixer_.up_proj);
        note_lin(lm_head_draft_);
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    const Q4LayerWeights& first = layers_[layer_begin_];
    std::fprintf(stderr, "[Qwen4] Loaded %dL (dense=%db, %s=%d/%db, hc=%db, lmh=%db, mtp=%s, draftV=%d) in %.2fs | VRAM weights=%.2f GiB\n",
                 local_layers(), first.in_proj_qkvz.bits, E > 0 ? "moe" : "mlp",
                 E > 0 ? first.exp_gate_up.bits : first.sh_gate_up.bits, E > 0 ? first.exp_down.bits : first.sh_down.bits,
                 use_int8_hc_ ? 8 : 16, use_int8_lmh_ ? 8 : 16, cfg_.has_mtp ? "yes" : "no", has_shadow_lm_head_ ? lm_head_draft_.N : 0,
                 dt, (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Qwen4Engine::alloc_scratch_and_kv() {
    const int M = max_batch_;
    const int H = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_dim();
    const int hc_lr = cfg_.hc_lowrank;
    const int ple_dim = cfg_.ple_embed_dim;
    const int gdn_k_dim_loc = gdn_hk_local_ * cfg_.gdn_k_head_dim;
    const int gdn_v_dim_loc = gdn_hv_local_ * cfg_.gdn_v_head_dim;
    const int gdn_qkvz_dim = cfg_.gdn_qkvz_dim();
    const int gdn_ab_dim = cfg_.gdn_ab_dim();
    const int qsa_q_dim = cfg_.qsa_q_dim();
    const int qsa_qkvg_dim = cfg_.qsa_qkvg_dim();
    const int idx_q_dim = cfg_.idx_q_dim();
    const int idx_qk_dim = cfg_.idx_qk_dim();
    const int idx_sel_groups = cfg_.idx_sel_groups();
    const int max_lin_k = q4_max_linear_k(cfg_.mlp(), H, hc_dim, cfg_.gdn_v_dim(), qsa_q_dim);
    const int E = cfg_.num_experts;
    const int I_moe = cfg_.moe_intermediate_size;
    const int I_sh = cfg_.shared_expert_intermediate_size;
    const int P_max = M * cfg_.top_k;

    // Layer states & KV caches (sharded per rank in --tp N mode!)
    const Q4KvRow krow = k_row();
    const Q4KvRow vrow = v_row();
    size_t k_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * krow.data;
    size_t v_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * vrow.data;
    size_t k_per_qsa_full   = (size_t)max_seq_ * cfg_.num_kv_heads * krow.data;
    size_t v_per_qsa_full   = (size_t)max_seq_ * cfg_.num_kv_heads * vrow.data;
    size_t kv_scale_local   = (size_t)max_seq_ * qsa_hkv_local_ * kv_scale_row();
    size_t kv_scale_full    = (size_t)max_seq_ * cfg_.num_kv_heads * kv_scale_row();
    size_t kpool_bytes = (size_t)((max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim * 2;
    size_t gdn_c_qkv   = (size_t)(2 * gdn_k_dim_loc + gdn_v_dim_loc);

    int n_qsa_local = 0;
    for (int l = layer_begin_; l < layer_end_; ++l) {
        if (!layers_[l].is_linear) ++n_qsa_local;
    }
    {
        KvSlotGeometry g;
        g.qsa_layers = n_qsa_local;
        g.kv_row_bytes = (uint64_t)qsa_hkv_local_ * krow.data;
        g.kv_v_row_bytes = (uint64_t)qsa_hkv_local_ * vrow.data;
        g.scaled = kv_scaled();
        g.kv_scale_bytes = (uint64_t)qsa_hkv_local_ * kv_scale_row();
        g.idx_group_tokens = (uint64_t)cfg_.indexer_compress_ratio;
        g.idx_group_bytes = (uint64_t)cfg_.indexer_head_dim * 2ULL;
        g.mtp = cfg_.has_mtp && tp_rank_ == 0;
        g.mtp_row_bytes = (uint64_t)cfg_.num_kv_heads * krow.data;
        g.mtp_v_row_bytes = (uint64_t)cfg_.num_kv_heads * vrow.data;
        g.mtp_scale_bytes = (uint64_t)cfg_.num_kv_heads * kv_scale_row();
        kv_slot_shapes_ = kv_slot_ranges(g);
    }

    // Allocate fixed non-KV layer states first (PLE ring, GDN recurrent state, indexer ring)
    for (int l = layer_begin_; l < layer_end_; ++l) {
        auto& lw = layers_[l];
        if (lw.has_ple) {
            lw.ple_conv_ring = l0_.alloc_device(32ULL * hc_dim * 2, 64);
        }
        if (lw.is_linear) {
            const size_t save_rows = (size_t)std::min(max_decode_batch_, kMaxSingleVerifyM);
            lw.S_state      = l0_.alloc_device(gdn_sstate_layer_bytes(), 64);
            lw.conv_ring    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
            lw.raw_qkv_save = l0_.alloc_device(save_rows * gdn_c_qkv * 2, 64);
            lw.ab_save      = l0_.alloc_device(save_rows * (2 * gdn_hv_local_) * 2, 64);
        } else {
            lw.idx_raw_k_ring = l0_.alloc_device(64ULL * cfg_.indexer_head_dim * 2, 64);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        mtp_layer_.idx_raw_k_ring = l0_.alloc_device(64ULL * cfg_.indexer_head_dim * 2, 64);
        slot0_mtp_h_save_ = l0_.alloc_device((size_t)max_decode_batch_ * hc_dim * 2, 64);
    }
    if (tp_size_ > 1) {
        tp_slot_stride_ = M * H;
        d_tp_recv_       = l0_.alloc_device_peer((size_t)2 * tp_size_ * tp_slot_stride_ * 2, 64);
        d_tp_flags_      = l0_.alloc_device_peer((size_t)tp_size_ * sizeof(uint32_t), 64);
        d_tp_epoch_      = l0_.alloc_device(kTpEpochBytes, 64);
        d_tp_err_        = l0_.alloc_host(64, 64);
        d_tp_peer_bufs_  = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_flags_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_mixed_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_state_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        l0_.memset_zero(d_tp_flags_, (size_t)tp_size_ * sizeof(uint32_t));
        l0_.memset_zero(d_tp_epoch_, kTpEpochBytes);
        std::memset(d_tp_err_, 0, 64);
    }

    // Static reusable activation arena
    d_positions_   = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_mrope_pos_   = l0_.alloc_device((size_t)M * 3u * sizeof(int), 64);
    d_emb_in_      = l0_.alloc_device((size_t)M * H * 2, 64);
    d_ple_in_      = l0_.alloc_device((size_t)M * ple_dim * 2, 64);
    // d_hc_state_ / d_mixed_ are all-gather targets written by peer ranks under TP (setup_tp_peers).
    d_hc_state_    = (tp_size_ > 1 || pp_stage()) ? l0_.alloc_device_peer((size_t)M * hc_dim * 2, 64)
                                    : l0_.alloc_device((size_t)M * hc_dim * 2, 64);
    d_hc_norm_     = l0_.alloc_device((size_t)M * hc_dim * 2, 64);
    d_hc_norm_i8_  = l0_.alloc_device((size_t)M * hc_dim, 64);
    d_hc_norm_sx_  = l0_.alloc_device((size_t)M * cfg_.hc_count * sizeof(float), 64);
    d_hc_lr_i8_    = l0_.alloc_device((size_t)M * hc_lr, 64);
    d_hc_lr_sx_    = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_lm_xi8_      = l0_.alloc_device((size_t)max_decode_batch_ * H, 64);
    d_lm_sx_       = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(float), 64);
    d_moe_x_rot_   = l0_.alloc_device((size_t)std::max(max_decode_batch_, kMaxSingleVerifyM) * H * 2, 64);
    d_dense_x_rot_ = l0_.alloc_device((size_t)std::max(max_decode_batch_, 16) * max_lin_k * 2, 64);
    d_moe_act_rot_ = l0_.alloc_device((size_t)std::max(max_decode_batch_, kMaxSingleVerifyM) * (cfg_.top_k + 1) * I_moe * 2, 64);
    // int8_had128 prefill rotation target ([max_batch_, 8192] BF16); absent for every other checkpoint.
    if (has_i8_had128_) d_i8_x_rot_ = l0_.alloc_device((size_t)M * max_lin_k * 2, 64);
    d_hc_lr_       = l0_.alloc_device((size_t)M * hc_lr * 2, 64);
    d_hc_inj_      = l0_.alloc_device((size_t)M * cfg_.hc_count * sizeof(float), 64);
    d_hc_partial_inj_ = l0_.alloc_device((size_t)M * cfg_.hc_count * 4 * sizeof(float), 64);
    if (hc_fast_ || use_w8a16_hc_) {
        const size_t n_dn = (size_t)cfg_.hc_lowrank / 16, n_up = (size_t)H / 128;
        d_hc_dn_part_ = l0_.alloc_device(n_dn * 16 * kMaxSingleVerifyM * 16 * sizeof(float), 64);
        d_hc_cnt_     = l0_.alloc_device((n_dn + n_up) * sizeof(uint32_t), 64);
        l0_.memset_zero(d_hc_cnt_, (n_dn + n_up) * sizeof(uint32_t));
    }
    d_router_cnt_ = l0_.alloc_device(64, 64);
    l0_.memset_zero(d_router_cnt_, 64);
    if (cfg_.num_experts > 0 && I_moe >= 128) {
        const size_t n_rows = (size_t)std::max(8, max_decode_batch_) * (size_t)std::max(1, cfg_.top_k) +
                              (size_t)std::max(8, max_decode_batch_) + 1u;
        const size_t n_blks = (size_t)I_moe / 128u;
        d_moe_gu_cnt_bytes_ = std::max<size_t>(64, n_rows * n_blks * sizeof(uint32_t));
        d_moe_gu_cnt_ = l0_.alloc_device(d_moe_gu_cnt_bytes_, 64);
        l0_.memset_zero(d_moe_gu_cnt_, d_moe_gu_cnt_bytes_);
    }
    d_mixed_       = (tp_size_ > 1) ? l0_.alloc_device_peer((size_t)M * H * 2, 64)
                                    : l0_.alloc_device((size_t)M * H * 2, 64);
    d_blk_out_     = l0_.alloc_device((size_t)M * H * 2, 64);
    // MTP scratch exists only when the MTP layer was loaded (rank 0 with has_mtp): --no-mtp / no mtp.* tensors
    // would otherwise pay ~24 MiB at M=1024 (48 MiB at M=2048) for buffers nothing reads.
    if (cfg_.has_mtp && tp_rank_ == 0) {
        d_h_pre_mixer_ = l0_.alloc_device((size_t)M * hc_dim * 2, 64);
        d_mtp_h_       = l0_.alloc_device((size_t)max_decode_batch_ * hc_dim * 2, 64);
        d_mtp_en_      = l0_.alloc_device((size_t)M * H * 2, 64);
        d_mtp_hn_      = l0_.alloc_device((size_t)M * hc_dim * 2, 64);
        d_mtp_fe_      = l0_.alloc_device((size_t)M * H * 2, 64);
    }

    // Phase-aliased scratch arena. A layer runs PLE -> attn HC -> GDN|QSA -> mlp HC -> MoE on one in-order queue,
    // and every phase hands its result to the next only through buffers outside the arena (d_hc_state_, d_mixed_,
    // d_blk_out_, d_hc_norm_, d_topk_w_, d_sh_gate_, d_xi8_/d_sx_, rotation targets). So the transient buffers of
    // different phases are never live at once and share one allocation. Kept out on purpose:
    //   d_ple_gvn_       enqueue_commit_body reads the verify step's rows after GDN/QSA/MoE ran.
    //   d_qsa_union_cnt_ read back after the whole step by the XE_TS diagnostic in forward_batch.
    //   d_topk_w_, d_sh_gate_ held across sub-chunks in forward_prefill_layer_major.
    // d_exp_out_ joins MoE: layer-major prefill writes it only in the expert waves after every run_chunk_layer.
    struct ScratchPhase {
        std::vector<std::pair<void**, size_t>> bufs;
        size_t bytes = 0;
        // 64 KiB offsets keep the slack a separate device allocation had, so a tile that overruns its
        // buffer by a partial row still lands in padding rather than in the next buffer of the same phase.
        static size_t align(size_t b) { return (b + 65535) & ~(size_t)65535; }
        void add(void** p, size_t b) { bufs.push_back({p, b}); bytes += align(b); }
    };
    ScratchPhase ph_ple, ph_hc, ph_gdn, ph_qsa, ph_moe;

    ph_hc.add(&d_hc_up_, (size_t)M * hc_dim * 2);

    ph_ple.add(&d_ple_key_, (size_t)M * hc_dim * 2);
    ph_ple.add(&d_ple_val_, (size_t)M * H * 2);
    ph_ple.add(&d_ple_gv_,  (size_t)M * hc_dim * 2);
    d_ple_gvn_     = l0_.alloc_device((size_t)M * hc_dim * 2, 64);

    ph_gdn.add(&d_qkvz_,     (size_t)M * gdn_qkvz_dim * 2);
    ph_gdn.add(&d_qkv_conv_, (size_t)M * cfg_.gdn_qkv_dim() * 2);
    ph_gdn.add(&d_ab_,       (size_t)M * gdn_ab_dim * 2);
    ph_gdn.add(&d_gdn_o_,    (size_t)M * cfg_.gdn_v_dim() * 2);
    ph_gdn.add(&d_gdn_y_,    (size_t)M * cfg_.gdn_v_dim() * 2);
    ph_gdn.add(&d_gdn_qn_,   (size_t)M * cfg_.gdn_num_k_heads * cfg_.gdn_k_head_dim * sizeof(float));
    ph_gdn.add(&d_gdn_kn_,   (size_t)M * cfg_.gdn_num_k_heads * cfg_.gdn_k_head_dim * sizeof(float));
    ph_gdn.add(&d_gdn_dec_,  (size_t)M * cfg_.gdn_num_v_heads * sizeof(float));
    ph_gdn.add(&d_gdn_bet_,  (size_t)M * cfg_.gdn_num_v_heads * sizeof(float));
    int max_wy_chunks = (M + 63) / 64;
    size_t wy_m_pad = (size_t)max_wy_chunks * 64;
    ph_gdn.add(&d_wy_w_,     (size_t)gdn_hv_local_ * wy_m_pad * cfg_.gdn_k_head_dim * 2);
    ph_gdn.add(&d_wy_u_,     (size_t)gdn_hv_local_ * wy_m_pad * cfg_.gdn_k_head_dim * 2);
    ph_gdn.add(&d_wy_kd_,    (size_t)gdn_hv_local_ * wy_m_pad * cfg_.gdn_k_head_dim * 2);
    ph_gdn.add(&d_wy_qd_,    (size_t)gdn_hv_local_ * wy_m_pad * cfg_.gdn_k_head_dim * 2);
    ph_gdn.add(&d_wy_qk_,    (size_t)gdn_hv_local_ * max_wy_chunks * 64 * 64 * 2);
    ph_gdn.add(&d_wy_gend_,  (size_t)gdn_hv_local_ * max_wy_chunks * sizeof(float));

    ph_qsa.add(&d_qkv_gate_, (size_t)M * qsa_qkvg_dim * 2);
    if (has_lora_) {
        d_lora_h_ = l0_.alloc_device((size_t)M * 64 * sizeof(float), 64);
    }
    ph_qsa.add(&d_q_,        (size_t)M * qsa_q_dim * 2);
    ph_qsa.add(&d_gate_,     (size_t)M * qsa_q_dim * 2);
    ph_qsa.add(&d_attn_out_, (size_t)M * qsa_q_dim * 2);

    // Mid_o sized to cover max(8*16*128, M*16*1) * 256 * 4 = 16 MiB!
    mid_slots_ = std::max((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_, (size_t)M * cfg_.num_heads);
    d_mid_o_       = l0_.alloc_device(mid_slots_ * cfg_.head_dim * sizeof(float), 64);
    d_mid_ml_      = l0_.alloc_device(mid_slots_ * 2 * sizeof(float), 64);

    ph_qsa.add(&d_idx_qk_,   (size_t)M * idx_qk_dim * 2);
    ph_qsa.add(&d_idx_q_,    (size_t)M * idx_q_dim * 2);
    // Indexer scores buffer: [rows, max_seq_/4] FP32. min(M, 128) rows always fit; for M > 128 the buffer grows to
    // kIdxScoreL2Bytes so short-context prefill scores and selects many more rows per launch (qwen4_idx_q_tile).
    size_t max_groups = (size_t)((max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio);
    ph_qsa.add(&d_idx_scores_, qwen4_idx_scores_floats(M, max_groups) * sizeof(float));
    ph_qsa.add(&d_idx_sel_,  (size_t)M * idx_sel_groups * sizeof(int));
    size_t n_qsa_tiles = (size_t)((M + 7) / 8);
    ph_qsa.add(&d_qsa_union_g_,    n_qsa_tiles * 8 * idx_sel_groups * sizeof(int));
    ph_qsa.add(&d_qsa_union_mask_, n_qsa_tiles * 8 * idx_sel_groups * sizeof(uint8_t));
    d_qsa_union_cnt_  = l0_.alloc_device(n_qsa_tiles * sizeof(int), 64);
    // Top-512 level-0 histograms: a dedicated allocation (the phase arena would overwrite it) that is zero between
    // launches, because qwen4_qsa_topk512_select re-zeroes each row qwen4_qsa_topk512_hist filled.
    const size_t topk_hist_bytes = (size_t)std::min(M, kQsaTopkHistRows) * kQsaTopkHistBins * sizeof(uint32_t);
    d_idx_topk_hist_ = l0_.alloc_device(topk_hist_bytes, 64);
    l0_.memset_zero(d_idx_topk_hist_, topk_hist_bytes);
    d_idx_topk_cand_ = l0_.alloc_device((size_t)kQsaTopkCandRegions * kQsaTopkCandPerRegion * sizeof(int), 64);
    d_idx_topk_cnt_  = l0_.alloc_device((size_t)kQsaTopkCandRegions * sizeof(uint32_t), 64);

    // MoE scratch
    ph_moe.add(&d_router_logits_, (size_t)M * (cfg_.num_experts + 1) * 2);
    ph_moe.add(&d_topk_ids_, (size_t)P_max * sizeof(int));
    d_topk_w_      = l0_.alloc_device((size_t)P_max * sizeof(float), 64);
    d_sh_gate_     = l0_.alloc_device((size_t)M * sizeof(float), 64);
    ph_moe.add(&d_sh_gu_,    (size_t)M * 2 * I_sh * 2);
    ph_moe.add(&d_sh_act_,   (size_t)M * I_sh * 2);
    ph_moe.add(&d_sh_out_,   (size_t)M * H * 2);
    ph_moe.add(&d_exp_gu_,   (size_t)P_max * 2 * I_moe * 2);
    ph_moe.add(&d_exp_act_,  (size_t)(P_max + M) * I_moe * 2);
    ph_moe.add(&d_exp_out_,  (size_t)P_max * H * 2);
    // [NB, E + 1] I32 per-chunk bucket counts of qwen4_moe_bucket_slm_hist (the global-atomic fallback uses row 0).
    ph_moe.add(&d_moe_counts_, (size_t)std::max(1, (P_max + kMoeBucketChunk - 1) / kMoeBucketChunk) * (E + 1) * sizeof(int));
    ph_moe.add(&d_moe_perm_, (size_t)P_max * sizeof(int));
    ph_moe.add(&d_moe_inv_perm_, (size_t)P_max * sizeof(int));
    int max_tiles  = P_max / 32 + E + 1;
    ph_moe.add(&d_moe_tiles_, (size_t)max_tiles * 3 * sizeof(int));
    // Group table: M <= 8 uses [3 * moe_grp_stride_] (stride 64 for top_k <= 8, 128 for top_k <= 16);
    // M = 9..16 single-pass uses [4 * moe_grp_stride16_] (stride 128 for top_k <= 8, 256 for top_k <= 16).
    moe_grp_stride_   = (8 * cfg_.top_k <= 64) ? 64 : 128;
    moe_grp_stride16_ = (kMaxSingleVerifyM * cfg_.top_k <= 128) ? 128 : 256;
    d_moe_grp_        = l0_.alloc_device((size_t)4 * moe_grp_stride16_ * sizeof(int), 64);
    ph_moe.add(&d_moe_ntiles_, 64 * sizeof(int)); // [64] I32: one tile count per prefill wave
    ph_moe.add(&d_moe_xi8_,  (size_t)P_max * H);
    ph_moe.add(&d_moe_sx_,   (size_t)P_max * sizeof(float));

    {
        ScratchPhase* phases[] = {&ph_ple, &ph_hc, &ph_gdn, &ph_qsa, &ph_moe};
        size_t unaliased = 0;
        phase_scratch_bytes_ = 0;
        for (const ScratchPhase* ph : phases) {
            unaliased += ph->bytes;
            phase_scratch_bytes_ = std::max(phase_scratch_bytes_, ph->bytes);
        }
        d_phase_scratch_ = l0_.alloc_device(phase_scratch_bytes_, 65536);
        for (const ScratchPhase* ph : phases) {
            size_t off = 0;
            for (const auto& [ptr, bytes] : ph->bufs) {
                *ptr = static_cast<uint8_t*>(d_phase_scratch_) + off;
                off += ScratchPhase::align(bytes);
            }
        }
        std::fprintf(stderr, "[Qwen4] Shared phase scratch arena: %.1f MiB (saved %.1f MiB vs unaliased; PLE %.1f / HC %.1f / GDN %.1f / QSA %.1f / MoE %.1f MiB)\n",
                     (double)phase_scratch_bytes_ / 1048576.0, (double)(unaliased - phase_scratch_bytes_) / 1048576.0,
                     (double)ph_ple.bytes / 1048576.0, (double)ph_hc.bytes / 1048576.0, (double)ph_gdn.bytes / 1048576.0,
                     (double)ph_qsa.bytes / 1048576.0, (double)ph_moe.bytes / 1048576.0);
    }

    // Dense DPAS scratch
    d_xi8_         = l0_.alloc_device((size_t)2 * M * max_lin_k, 64);
    // One FP32 scale per row. mtp_forward runs mtp_fc_hid_ over hc_count * M rows, so with MTP an M-row
    // buffer overflowed into neighbouring allocations on prefill chunks longer than M / hc_count tokens.
    sx_rows_       = cfg_.has_mtp ? cfg_.hc_count * M : M;
    d_sx_          = l0_.alloc_device((size_t)sx_rows_ * sizeof(float), 64);
    d_ci32_dummy_  = l0_.alloc_device(64, 64);

    // LM head & top-K
    d_logits_        = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float), 64);
    d_draft_logits_bf16_ = l0_.alloc_device((size_t)cfg_.vocab_size * sizeof(uint16_t), 64);
    size_t max_lm_wg = (size_t)std::max(argmax_stage1_groups(cfg_.vocab_size), (cfg_.vocab_size + 7) / 8);
    d_wg_max_val_    = l0_.alloc_device((size_t)max_decode_batch_ * max_lm_wg * sizeof(float), 64);
    d_wg_max_idx_    = l0_.alloc_device((size_t)max_decode_batch_ * max_lm_wg * sizeof(int), 64);
    d_out_tok_       = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(int), 64);
    if (topk_fast_) {
        d_topk_wit_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * sizeof(float), 64);
        d_topk_wit_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * sizeof(int), 64);
    }
    d_topk_val_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device(2 * GpuTop64Mass::kMassWorkGroups * sizeof(float), 64);
    d_mass_          = l0_.alloc_device(2 * sizeof(float), 64);

    // Pinned host staging. TP ranks share rank 0's stage (wired by Qwen4TPGroup after construction);
    // non-zero TP ranks never allocate a duplicate host copy.
    const bool owns_host_stage = (tp_size_ == 1 || tp_rank_ == 0);
    if (owns_host_stage) {
        h_emb_stage_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)M * H * 2, 64));
        h_ple_stage_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)M * ple_dim * 2, 64));
        h_pos_stage_ = static_cast<int*>(l0_.alloc_host((size_t)M * sizeof(int), 64));
        // Pre-touch bank 0 and pre-allocate bank 1 for overlapped prefill so chunk 0 never faults host pages.
        std::memset(h_emb_stage_, 0, (size_t)M * H * 2);
        std::memset(h_ple_stage_, 0, (size_t)M * ple_dim * 2);
        if (tp_rank_ == 0 && !pp_stage() && M > max_decode_batch_) {
            ensure_prefetch_stage();
            std::memset(h_emb_prefetch_, 0, (size_t)M * H * 2);
            std::memset(h_ple_prefetch_, 0, (size_t)M * ple_dim * 2);
        }
    }
    h_commit_pos_stage_ = static_cast<int*>(l0_.alloc_host((size_t)kGraphSlots * (size_t)max_decode_batch_ * sizeof(int), 64));
    if (owns_host_stage) h_mrope_stage_ = static_cast<int*>(l0_.alloc_host((size_t)M * 3u * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(int), 64));
    if (ue_device_count_) {
        if (cfg_.num_experts > kUeBitmapMaxExperts) {
            throw std::runtime_error("Fail-closed: device-side unique-expert bitmap supports num_experts <= " +
                                     std::to_string(kUeBitmapMaxExperts) + " (got " + std::to_string(cfg_.num_experts) + ")");
        }
        const size_t bm_bytes = (size_t)cfg_.num_layers * (size_t)kUeBitmapWordsPerLayer * sizeof(uint32_t);
        d_ue_bitmap_ = l0_.alloc_device(bm_bytes, 64);
        d_ue_out_    = l0_.alloc_device(4u * sizeof(uint32_t), 64);
        h_ue_out_    = static_cast<uint32_t*>(l0_.alloc_host(4u * sizeof(uint32_t), 64));
        l0_.memset_zero(d_ue_bitmap_, bm_bytes);
        l0_.memset_zero(d_ue_out_, 4u * sizeof(uint32_t));
        std::memset(h_ue_out_, 0, 4u * sizeof(uint32_t));
    } else if (ue_collect_) {
        h_ue_ids_ = static_cast<int*>(l0_.alloc_host((size_t)cfg_.num_layers * max_decode_batch_ * cfg_.top_k * sizeof(int), 64));
        ue_seen_.assign((size_t)cfg_.num_layers, 0);
    }

    // Now allocate (or virtually reserve) Slot 0's KV caches after scratch is accounted for!
    if (kv_unified_) {
        const size_t safety = (size_t)vram_reserve_kv_pool_bytes(l0_.total_vram_bytes_);
        const size_t used = l0_.alloc_device_bytes_;
        size_t avail = (l0_.total_vram_bytes_ > used + safety) ? (l0_.total_vram_bytes_ - used - safety) : (256ULL << 20);
        size_t target_pool = (kv_pool_bytes_ > 0) ? kv_pool_bytes_ : avail;
        if (!l0_.vmem_init(target_pool)) {
            std::fprintf(stderr, "[Qwen4] WARNING: Level-Zero virtual memory unavailable; falling back to static KV slots\n");
            kv_unified_ = false;
        }
    }

    const int n_loc = local_layers();
    const size_t k_sink_local = kv_sink_bytes(kv_layout_.has_k_sink(), qsa_hkv_local_);
    const size_t v_sink_local = kv_sink_bytes(kv_layout_.has_v_sink(), qsa_hkv_local_);
    const size_t k_sink_full  = kv_sink_bytes(kv_layout_.has_k_sink(), cfg_.num_kv_heads);
    const size_t v_sink_full  = kv_sink_bytes(kv_layout_.has_v_sink(), cfg_.num_kv_heads);
    if (kv_unified_) {
        slot0_vm_k_.assign((size_t)n_loc, -1);
        slot0_vm_v_.assign((size_t)n_loc, -1);
        slot0_vm_ks_.assign((size_t)n_loc, -1);
        slot0_vm_vs_.assign((size_t)n_loc, -1);
        slot0_vm_pool_.assign((size_t)n_loc, -1);
        for (int l = layer_begin_; l < layer_end_; ++l) {
            auto& lw = layers_[l];
            if (lw.is_linear) continue;
            const size_t sl = (size_t)(l - layer_begin_);
            slot0_vm_k_[sl]    = l0_.vmem_reserve(k_per_qsa_local, &lw.k_cache);
            slot0_vm_v_[sl]    = l0_.vmem_reserve(v_per_qsa_local, &lw.v_cache);
            if (kv_scaled()) {
                slot0_vm_ks_[sl] = l0_.vmem_reserve(kv_scale_local, &lw.k_scale);
                slot0_vm_vs_[sl] = l0_.vmem_reserve(kv_scale_local, &lw.v_scale);
            }
            if (k_sink_local) lw.k_sink = l0_.alloc_device(k_sink_local, 64);
            if (v_sink_local) lw.v_sink = l0_.alloc_device(v_sink_local, 64);
            slot0_vm_pool_[sl] = l0_.vmem_reserve(kpool_bytes, &lw.idx_k_pool);
        }
        if (cfg_.has_mtp && tp_rank_ == 0) {
            slot0_vm_mtp_k_    = l0_.vmem_reserve(k_per_qsa_full, &mtp_layer_.k_cache);
            slot0_vm_mtp_v_    = l0_.vmem_reserve(v_per_qsa_full, &mtp_layer_.v_cache);
            if (kv_scaled()) {
                slot0_vm_mtp_ks_ = l0_.vmem_reserve(kv_scale_full, &mtp_layer_.k_scale);
                slot0_vm_mtp_vs_ = l0_.vmem_reserve(kv_scale_full, &mtp_layer_.v_scale);
            }
            if (k_sink_full) mtp_layer_.k_sink = l0_.alloc_device(k_sink_full, 64);
            if (v_sink_full) mtp_layer_.v_sink = l0_.alloc_device(v_sink_full, 64);
            slot0_vm_mtp_pool_ = l0_.vmem_reserve(kpool_bytes, &mtp_layer_.idx_k_pool);
        }
        std::fprintf(stderr, "[Qwen4] Total VRAM allocated (weights + M=%d arena, kv=%s unified-paged@%d, pool<=%.2f GiB): %.2f GiB\n",
                     max_batch_, q4_kv_layout_name(kv_layout_).c_str(), max_seq_,
                     (double)(l0_.vmem_max_chunks() * l0_.vmem_chunk_bytes()) / (1024.0 * 1024.0 * 1024.0),
                     (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    } else {
        const uint64_t kv_alloc_before = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
        for (int l = layer_begin_; l < layer_end_; ++l) {
            auto& lw = layers_[l];
            if (lw.is_linear) continue;
            lw.k_cache        = l0_.alloc_device(k_per_qsa_local, 64);
            lw.v_cache        = l0_.alloc_device(v_per_qsa_local, 64);
            if (kv_scaled()) {
                lw.k_scale    = l0_.alloc_device(kv_scale_local, 64);
                lw.v_scale    = l0_.alloc_device(kv_scale_local, 64);
            }
            if (k_sink_local) lw.k_sink = l0_.alloc_device(k_sink_local, 64);
            if (v_sink_local) lw.v_sink = l0_.alloc_device(v_sink_local, 64);
            lw.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
        }
        if (cfg_.has_mtp && tp_rank_ == 0) {
            mtp_layer_.k_cache        = l0_.alloc_device(k_per_qsa_full, 64);
            mtp_layer_.v_cache        = l0_.alloc_device(v_per_qsa_full, 64);
            if (kv_scaled()) {
                mtp_layer_.k_scale    = l0_.alloc_device(kv_scale_full, 64);
                mtp_layer_.v_scale    = l0_.alloc_device(kv_scale_full, 64);
            }
            if (k_sink_full) mtp_layer_.k_sink = l0_.alloc_device(k_sink_full, 64);
            if (v_sink_full) mtp_layer_.v_sink = l0_.alloc_device(v_sink_full, 64);
            mtp_layer_.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
        }
        const uint64_t kv_alloc_after = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
        vram_static_kv_bytes_ += (kv_alloc_after >= kv_alloc_before) ? (kv_alloc_after - kv_alloc_before) : 0ULL;
        std::fprintf(stderr, "[Qwen4] Total VRAM allocated (weights + KV@%d + M=%d arena, kv=%s): %.2f GiB\n",
                     max_seq_, max_batch_, q4_kv_layout_name(kv_layout_).c_str(),
                     (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
}

void Qwen4Engine::set_vision_context(const Qwen4VisionContext& ctx) {
    vision_ctx_ = ctx;
    if (!slots_.empty() && active_slot_ >= 0 && active_slot_ < (int)slots_.size()) {
        slots_[active_slot_].mrope_delta = ctx.mrope_delta;
        slots_[active_slot_].mrope_tail = ctx.decode_tail();
    }
}

void Qwen4Engine::clear_vision_context() {
    vision_ctx_ = Qwen4VisionContext{};
    mrope_step_active_ = false;
    if (!slots_.empty() && active_slot_ >= 0 && active_slot_ < (int)slots_.size()) {
        slots_[active_slot_].mrope_delta = 0;
        slots_[active_slot_].mrope_tail = {};
    }
}

void Qwen4Engine::reset_state() {
    invalidate_prefill_prefetch();
    if (slice_in_flight_ && slice_slot_ == active_slot_) abort_prefill_layer_slice();
    flush_async_prefix_entry();
    clear_vision_context();
    token_history_.clear();
    for (int i = 0; i < total_state_layers(); ++i) {
        auto& lw = state_layer(i);
        if (lw.has_ple) l0_.memset_zero(lw.ple_conv_ring, 32ULL * cfg_.hc_dim() * 2);
        if (lw.is_linear) {
            size_t gdn_c_qkv = (size_t)(2 * gdn_hk_local_ * cfg_.gdn_k_head_dim + gdn_hv_local_ * cfg_.gdn_v_head_dim);
            l0_.memset_zero(lw.S_state,   gdn_sstate_layer_bytes());
            l0_.memset_zero(lw.conv_ring, 16ULL * gdn_c_qkv * 2);
        } else {
            l0_.memset_zero(lw.idx_raw_k_ring, 64ULL * cfg_.indexer_head_dim * 2);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        l0_.memset_zero(mtp_layer_.idx_raw_k_ring, 64ULL * cfg_.indexer_head_dim * 2);
    }
    if (d_router_cnt_) l0_.memset_zero(d_router_cnt_, 64);
    if (d_moe_gu_cnt_) l0_.memset_zero(d_moe_gu_cnt_, d_moe_gu_cnt_bytes_);
    if (d_ue_bitmap_) l0_.memset_zero(d_ue_bitmap_, (size_t)cfg_.num_layers * (size_t)kUeBitmapWordsPerLayer * sizeof(uint32_t));
    if (d_ue_out_) l0_.memset_zero(d_ue_out_, 4u * sizeof(uint32_t));
    l0_.sync();
    imm_dirty_ = false;
}

namespace {

struct RankSnapshotSizes {
    const size_t ple;
    const size_t idx_ring;
    const size_t state, conv, k, v, kv_scale, k_sink, v_sink, idx_pool, mtp_k, mtp_v, mtp_kv_scale, mtp_k_sink, mtp_v_sink;
    const bool has_mtp;

    RankSnapshotSizes(const Qwen4Engine& engine, int len, bool include_mtp)
        : ple(32ULL * engine.cfg_.hc_dim() * 2),
          idx_ring(64ULL * engine.cfg_.indexer_head_dim * 2),
          state(engine.gdn_sstate_layer_bytes()),
          conv(16ULL * (2 * engine.gdn_hk_local_ * engine.cfg_.gdn_k_head_dim + engine.gdn_hv_local_ * engine.cfg_.gdn_v_head_dim) * 2),
          k((size_t)len * engine.qsa_hkv_local_ * engine.k_row().data),
          v((size_t)len * engine.qsa_hkv_local_ * engine.v_row().data),
          kv_scale((size_t)len * engine.qsa_hkv_local_ * engine.kv_scale_row()),
          k_sink(engine.kv_sink_bytes(engine.kv_layout_.has_k_sink(), engine.qsa_hkv_local_)),
          v_sink(engine.kv_sink_bytes(engine.kv_layout_.has_v_sink(), engine.qsa_hkv_local_)),
          idx_pool(((size_t)len + engine.cfg_.indexer_compress_ratio - 1) / engine.cfg_.indexer_compress_ratio * engine.cfg_.indexer_head_dim * 2),
          mtp_k((size_t)len * engine.cfg_.num_kv_heads * engine.k_row().data),
          mtp_v((size_t)len * engine.cfg_.num_kv_heads * engine.v_row().data),
          mtp_kv_scale((size_t)len * engine.cfg_.num_kv_heads * engine.kv_scale_row()),
          mtp_k_sink(engine.kv_sink_bytes(engine.kv_layout_.has_k_sink(), engine.cfg_.num_kv_heads)),
          mtp_v_sink(engine.kv_sink_bytes(engine.kv_layout_.has_v_sink(), engine.cfg_.num_kv_heads)),
          has_mtp(include_mtp && engine.cfg_.has_mtp && engine.tp_rank_ == 0) {}
};

} // namespace

size_t Qwen4Engine::rank_snapshot_bytes(int len, bool include_mtp) const {
    const RankSnapshotSizes sizes(*this, len, include_mtp);
    size_t bytes = 0;
    bool has_ple = false;
    const int n_layers = total_state_layers();
    for (int l = 0; l < n_layers; ++l) {
        const auto& layer = state_layer(l);
        has_ple |= layer.has_ple;
        bytes += layer.is_linear ? sizes.state + sizes.conv
                                 : sizes.k + sizes.v + 2 * sizes.kv_scale + sizes.k_sink + sizes.v_sink + sizes.idx_ring + sizes.idx_pool;
    }
    if (has_ple) bytes += sizes.ple;
    if (sizes.has_mtp) {
        bytes += sizes.mtp_k + sizes.mtp_v + 2 * sizes.mtp_kv_scale + sizes.mtp_k_sink + sizes.mtp_v_sink + sizes.idx_ring + sizes.idx_pool;
    }
    return bytes;
}

size_t Qwen4Engine::prefix_snapshot_bytes(int len, bool include_mtp) const {
    return (size_t)len * sizeof(int32_t) + rank_snapshot_bytes(len, include_mtp);
}

Q4RankSnapshot Qwen4Engine::capture_rank_snapshot(int len, bool include_mtp) {
    if (len <= 0 || len > max_seq_) {
        throw std::runtime_error("capture_rank_snapshot: len out of range");
    }
    l0_.drain_deferred();
    l0_.sync();
    imm_dirty_ = false;

    // `snap` holds the d2h destinations until the final sync below; an exception must not free them first.
    const L0Runtime::DmaUnwindGuard dma_guard(l0_);
    const RankSnapshotSizes sizes(*this, len, include_mtp);
    Q4RankSnapshot snap;
    snap.len = len;
    snap.has_mtp = sizes.has_mtp;
    snap.gdn_state_dtype = gdn_state_dtype_;
    const int n_layers = total_state_layers();
    snap.S_state.resize(n_layers);
    snap.conv_ring.resize(n_layers);
    snap.k_cache.resize(n_layers);
    snap.v_cache.resize(n_layers);
    snap.k_scale.resize(n_layers);
    snap.v_scale.resize(n_layers);
    snap.k_sink.resize(n_layers);
    snap.v_sink.resize(n_layers);
    snap.idx_raw_k_ring.resize(n_layers);
    snap.idx_k_pool.resize(n_layers);

    const size_t blk_k       = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * k_row().data;
    const size_t blk_v       = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * v_row().data;
    const size_t blk_sc      = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * kv_scale_row();
    const size_t blk_pool    = (size_t)(Q4CowBuf::kBlockTokens / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim * 2;
    const size_t blk_mtp_k   = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * k_row().data;
    const size_t blk_mtp_v   = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * v_row().data;
    const size_t blk_mtp_sc  = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * kv_scale_row();

    auto d2h_cow = [&](Q4CowBuf& dst, const void* src_dev, size_t nbytes, size_t blk_bytes) {
        dst.blocks.clear();
        dst.total_bytes = nbytes;
        dst.block_bytes = blk_bytes;
        if (nbytes == 0) return;
        const size_t step = (blk_bytes > 0) ? blk_bytes : nbytes;
        dst.blocks.reserve((nbytes + step - 1) / step);
        const uint8_t* src_u8 = static_cast<const uint8_t*>(src_dev);
        for (size_t off = 0; off < nbytes; off += step) {
            const size_t bl = std::min(step, nbytes - off);
            auto blk = std::make_shared<std::vector<uint8_t>>(bl);
            l0_.d2h(blk->data(), src_u8 + off, bl);
            dst.blocks.push_back(std::move(blk));
        }
    };

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (lw.has_ple) {
            snap.ple_conv_ring.resize(sizes.ple);
            l0_.d2h(snap.ple_conv_ring.data(), lw.ple_conv_ring, snap.ple_conv_ring.size());
        }
        if (lw.is_linear) {
            snap.S_state[l].resize(sizes.state);
            snap.conv_ring[l].resize(sizes.conv);
            l0_.d2h(snap.S_state[l].data(), lw.S_state, sizes.state);
            l0_.d2h(snap.conv_ring[l].data(), lw.conv_ring, sizes.conv);
        } else {
            d2h_cow(snap.k_cache[l], lw.k_cache, sizes.k, blk_k);
            d2h_cow(snap.v_cache[l], lw.v_cache, sizes.v, blk_v);
            if (kv_scaled()) {
                d2h_cow(snap.k_scale[l], lw.k_scale, sizes.kv_scale, blk_sc);
                d2h_cow(snap.v_scale[l], lw.v_scale, sizes.kv_scale, blk_sc);
            }
            if (sizes.k_sink > 0) {
                snap.k_sink[l].resize(sizes.k_sink);
                l0_.d2h(snap.k_sink[l].data(), lw.k_sink, sizes.k_sink);
            }
            if (sizes.v_sink > 0) {
                snap.v_sink[l].resize(sizes.v_sink);
                l0_.d2h(snap.v_sink[l].data(), lw.v_sink, sizes.v_sink);
            }
            snap.idx_raw_k_ring[l].resize(sizes.idx_ring);
            l0_.d2h(snap.idx_raw_k_ring[l].data(), lw.idx_raw_k_ring, sizes.idx_ring);
            d2h_cow(snap.idx_k_pool[l], lw.idx_k_pool, sizes.idx_pool, blk_pool);
        }
    }
    if (snap.has_mtp) {
        d2h_cow(snap.mtp_k_cache, mtp_layer_.k_cache, sizes.mtp_k, blk_mtp_k);
        d2h_cow(snap.mtp_v_cache, mtp_layer_.v_cache, sizes.mtp_v, blk_mtp_v);
        if (kv_scaled()) {
            d2h_cow(snap.mtp_k_scale, mtp_layer_.k_scale, sizes.mtp_kv_scale, blk_mtp_sc);
            d2h_cow(snap.mtp_v_scale, mtp_layer_.v_scale, sizes.mtp_kv_scale, blk_mtp_sc);
        }
        if (sizes.mtp_k_sink > 0) {
            snap.mtp_k_sink.resize(sizes.mtp_k_sink);
            l0_.d2h(snap.mtp_k_sink.data(), mtp_layer_.k_sink, sizes.mtp_k_sink);
        }
        if (sizes.mtp_v_sink > 0) {
            snap.mtp_v_sink.resize(sizes.mtp_v_sink);
            l0_.d2h(snap.mtp_v_sink.data(), mtp_layer_.v_sink, sizes.mtp_v_sink);
        }
        snap.mtp_idx_raw_k_ring.resize(sizes.idx_ring);
        l0_.d2h(snap.mtp_idx_raw_k_ring.data(), mtp_layer_.idx_raw_k_ring, sizes.idx_ring);
        d2h_cow(snap.mtp_idx_k_pool, mtp_layer_.idx_k_pool, sizes.idx_pool, blk_pool);
    }
    l0_.sync();
    return snap;
}

void Qwen4Engine::restore_rank_snapshot(const Q4RankSnapshot& snap, const std::vector<int32_t>& tokens) {
    flush_async_prefix_entry();
    if (snap.len <= 0 || snap.len > max_seq_ || (int)tokens.size() != snap.len) {
        throw std::runtime_error("restore_rank_snapshot: invalid snapshot length");
    }
    const int n_layers = total_state_layers();
    if ((int)snap.S_state.size() != n_layers) {
        throw std::runtime_error("restore_rank_snapshot: layer count mismatch");
    }
    validate_q4_rank_snapshot_gdn_dtype(snap, gdn_state_dtype_, gdn_sstate_layer_bytes());
    l0_.drain_deferred();
    ensure_slot_kv_capacity(active_slot_, snap.len);
    token_history_ = tokens;
    // All source buffers belong to caller-owned `snap` and are synchronized by l0_.sync() below. The caller
    // may free `snap` once this throws, so an exception drains the copies first.
    const L0Runtime::DmaUnwindGuard dma_guard(l0_);
    auto upload_vec = [&](void* dst, const std::vector<uint8_t>& src) {
        if (!src.empty()) {
            const void* ptr = src.data();
            l0_.h2d(dst, ptr, src.size());
        }
    };
    auto upload_cow = [&](void* dst, const Q4CowBuf& src) {
        if (src.empty()) return;
        uint8_t* dst_u8 = static_cast<uint8_t*>(dst);
        size_t off = 0;
        for (const auto& blk : src.blocks) {
            if (blk && !blk->empty()) {
                const void* ptr = blk->data();
                l0_.h2d(dst_u8 + off, ptr, blk->size());
                off += blk->size();
            }
        }
    };
    for (int l = 0; l < n_layers; ++l) {
        auto& lw = state_layer(l);
        if (lw.has_ple) upload_vec(lw.ple_conv_ring, snap.ple_conv_ring);
        if (lw.is_linear) {
            upload_vec(lw.S_state, snap.S_state[l]);
            upload_vec(lw.conv_ring, snap.conv_ring[l]);
        } else {
            upload_cow(lw.k_cache, snap.k_cache[l]);
            upload_cow(lw.v_cache, snap.v_cache[l]);
            if (kv_scaled()) {
                upload_cow(lw.k_scale, snap.k_scale[l]);
                upload_cow(lw.v_scale, snap.v_scale[l]);
            }
            if (kv_layout_.has_k_sink() && l < (int)snap.k_sink.size()) upload_vec(lw.k_sink, snap.k_sink[l]);
            if (kv_layout_.has_v_sink() && l < (int)snap.v_sink.size()) upload_vec(lw.v_sink, snap.v_sink[l]);
            upload_vec(lw.idx_raw_k_ring, snap.idx_raw_k_ring[l]);
            upload_cow(lw.idx_k_pool, snap.idx_k_pool[l]);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        if (snap.has_mtp) {
            upload_cow(mtp_layer_.k_cache, snap.mtp_k_cache);
            upload_cow(mtp_layer_.v_cache, snap.mtp_v_cache);
            if (kv_scaled()) {
                upload_cow(mtp_layer_.k_scale, snap.mtp_k_scale);
                upload_cow(mtp_layer_.v_scale, snap.mtp_v_scale);
            }
            if (kv_layout_.has_k_sink()) upload_vec(mtp_layer_.k_sink, snap.mtp_k_sink);
            if (kv_layout_.has_v_sink()) upload_vec(mtp_layer_.v_sink, snap.mtp_v_sink);
            upload_vec(mtp_layer_.idx_raw_k_ring, snap.mtp_idx_raw_k_ring);
            upload_cow(mtp_layer_.idx_k_pool, snap.mtp_idx_k_pool);
        } else {
            l0_.memset_zero(mtp_layer_.idx_raw_k_ring, 64ULL * cfg_.indexer_head_dim * 2);
        }
    }
    l0_.sync();
    imm_dirty_ = false;
}

std::shared_ptr<Q4PrefixEntry> Qwen4Engine::capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp) {
    auto entry = std::make_shared<Q4PrefixEntry>();
    entry->tokens = tokens;
    entry->has_mtp = (include_mtp && cfg_.has_mtp);
    entry->gdn_state_dtype = gdn_state_dtype_;
    entry->ranks.resize(1);
    entry->ranks[0] = capture_rank_snapshot((int)tokens.size(), include_mtp);
    entry->recompute_bytes();
    return entry;
}

void Qwen4Engine::restore_prefix_entry(const Q4PrefixEntry& entry) {
    invalidate_prefill_prefetch();
    if (entry.gdn_state_dtype != gdn_state_dtype_) {
        throw std::runtime_error(
            std::string("Fail-closed: restore_prefix_entry GDN S_state dtype mismatch (entry=") +
            gdn_sstate_dtype_name(entry.gdn_state_dtype) + ", engine=" +
            gdn_sstate_dtype_name(gdn_state_dtype_) + ")");
    }
    if (entry.ranks.size() != 1) {
        throw std::runtime_error("restore_prefix_entry: rank count mismatch");
    }
    restore_rank_snapshot(entry.ranks[0], entry.tokens);
}

// Tier-2 mid-prompt checkpoint: the state after exactly the first `len` prompt tokens, the snapshot
// capture_prefix_entry takes for a prompt of that length. Call it right after the prefill chunk ending at
// `len` and its MTP feed completed; qwen4_prefix_cache.hpp says which `len` reproduce bit-exactly.
std::shared_ptr<Q4PrefixEntry> Qwen4Engine::capture_prefix_prefix(const std::vector<int32_t>& prompt, int len,
                                                                  bool include_mtp) {
    if (len <= 0 || len >= (int)prompt.size()) {
        throw std::runtime_error("capture_prefix_prefix: len must be a strict prefix length");
    }
    return capture_prefix_entry(std::vector<int32_t>(prompt.begin(), prompt.begin() + len), include_mtp);
}

bool Qwen4Engine::begin_async_rank_snapshot(int len, bool include_mtp) {
    if (pending_snap_.active) cancel_async_rank_snapshot();
    if (snap_async_disabled_ || env_flag_on("XE_NO_ASYNC_PREFIX_CAPTURE")) return false;
    if (len <= 0 || len > max_seq_) return false;
    if (!l0_.has_copy_engine() && !l0_.init_copy_engine(1)) {
        snap_async_disabled_ = true;
        return false;
    }
    const RankSnapshotSizes sizes(*this, len, include_mtp);
    const int n_layers = total_state_layers();
    const size_t pool_row_bytes = (size_t)cfg_.indexer_head_dim * 2;
    const size_t complete_pool_bytes = (size_t)(len / cfg_.indexer_compress_ratio) * pool_row_bytes;
    const size_t partial_pool_bytes = (len % cfg_.indexer_compress_ratio != 0) ? pool_row_bytes : 0;

    bool has_ple = false;
    size_t mutable_bytes = 0;
    size_t max_mutable_bytes = 0;
    size_t append_bytes = 0;
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        has_ple |= lw.has_ple;
        if (lw.is_linear) {
            mutable_bytes += sizes.state + sizes.conv;
            max_mutable_bytes += sizes.state + sizes.conv;
        } else {
            mutable_bytes += sizes.idx_ring + partial_pool_bytes + sizes.k_sink + sizes.v_sink;
            max_mutable_bytes += sizes.idx_ring + pool_row_bytes + sizes.k_sink + sizes.v_sink;
            append_bytes += sizes.k + sizes.v + sizes.kv_scale * 2 + complete_pool_bytes;
        }
    }
    if (has_ple) {
        mutable_bytes += sizes.ple;
        max_mutable_bytes += sizes.ple;
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        max_mutable_bytes += sizes.idx_ring + pool_row_bytes + sizes.mtp_k_sink + sizes.mtp_v_sink;
    }
    if (sizes.has_mtp) {
        mutable_bytes += sizes.idx_ring + partial_pool_bytes + sizes.mtp_k_sink + sizes.mtp_v_sink;
        append_bytes += sizes.mtp_k + sizes.mtp_v + sizes.mtp_kv_scale * 2 + complete_pool_bytes;
    }
    const size_t total_bytes = mutable_bytes + append_bytes;

    try {
        if (d_snap_mutable_cap_ < max_mutable_bytes) {
            if (d_snap_mutable_) {
                l0_.free_device(d_snap_mutable_, d_snap_mutable_cap_);
                d_snap_mutable_ = nullptr;
                d_snap_mutable_cap_ = 0;
            }
            d_snap_mutable_ = l0_.alloc_device(max_mutable_bytes, 64);
            d_snap_mutable_cap_ = max_mutable_bytes;
        }
        if (h_snap_pinned_cap_ < total_bytes) {
            const size_t max_bytes = rank_snapshot_bytes(max_seq_, cfg_.has_mtp && tp_rank_ == 0);
            const size_t grow_bytes = std::min(max_bytes, std::max(total_bytes, h_snap_pinned_cap_ * 2));
            if (h_snap_pinned_) {
                l0_.free_host(h_snap_pinned_);
                h_snap_pinned_ = nullptr;
                h_snap_pinned_cap_ = 0;
            }
            h_snap_pinned_ = static_cast<uint8_t*>(l0_.alloc_host_cached(grow_bytes, 64));
            h_snap_pinned_cap_ = grow_bytes;
        }
    } catch (...) {
        snap_async_disabled_ = true;
        return false;
    }

    // Phase 1 (CCS): stage mutable recurrent states + any partial idx_k_pool tail row into GPU staging.
    l0_.barrier();
    auto* d_mut = static_cast<uint8_t*>(d_snap_mutable_);
    size_t moff = 0;
    if (has_ple) {
        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = state_layer(l);
            if (lw.has_ple) {
                l0_.d2d(d_mut + moff, lw.ple_conv_ring, sizes.ple);
                moff += sizes.ple;
                break;
            }
        }
    }
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (lw.is_linear) {
            l0_.d2d(d_mut + moff, lw.S_state, sizes.state);     moff += sizes.state;
            l0_.d2d(d_mut + moff, lw.conv_ring, sizes.conv);    moff += sizes.conv;
        } else {
            l0_.d2d(d_mut + moff, lw.idx_raw_k_ring, sizes.idx_ring); moff += sizes.idx_ring;
            if (sizes.k_sink > 0) { l0_.d2d(d_mut + moff, lw.k_sink, sizes.k_sink); moff += sizes.k_sink; }
            if (sizes.v_sink > 0) { l0_.d2d(d_mut + moff, lw.v_sink, sizes.v_sink); moff += sizes.v_sink; }
            if (partial_pool_bytes > 0) {
                l0_.d2d(d_mut + moff, static_cast<const uint8_t*>(lw.idx_k_pool) + complete_pool_bytes, partial_pool_bytes);
                moff += partial_pool_bytes;
            }
        }
    }
    if (sizes.has_mtp) {
        l0_.d2d(d_mut + moff, mtp_layer_.idx_raw_k_ring, sizes.idx_ring); moff += sizes.idx_ring;
        if (sizes.mtp_k_sink > 0) { l0_.d2d(d_mut + moff, mtp_layer_.k_sink, sizes.mtp_k_sink); moff += sizes.mtp_k_sink; }
        if (sizes.mtp_v_sink > 0) { l0_.d2d(d_mut + moff, mtp_layer_.v_sink, sizes.mtp_v_sink); moff += sizes.mtp_v_sink; }
        if (partial_pool_bytes > 0) {
            l0_.d2d(d_mut + moff, static_cast<const uint8_t*>(mtp_layer_.idx_k_pool) + complete_pool_bytes, partial_pool_bytes);
            moff += partial_pool_bytes;
        }
    }
    l0_.sync();
    imm_dirty_ = false;

    // Phase 2 (BCS): the host-confirmed CCS staging handoff is complete, so stream the mutable block
    // and append-only [0..len) KV to pinned host RAM without a cross-engine event wait.
    size_t hoff = 0;
    if (mutable_bytes > 0) {
        l0_.d2h_bcs(h_snap_pinned_ + hoff, d_snap_mutable_, mutable_bytes, nullptr);
        hoff += mutable_bytes;
    }
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (!lw.is_linear) {
            l0_.d2h_bcs(h_snap_pinned_ + hoff, lw.k_cache, sizes.k, nullptr); hoff += sizes.k;
            l0_.d2h_bcs(h_snap_pinned_ + hoff, lw.v_cache, sizes.v, nullptr); hoff += sizes.v;
            if (kv_scaled()) {
                l0_.d2h_bcs(h_snap_pinned_ + hoff, lw.k_scale, sizes.kv_scale, nullptr); hoff += sizes.kv_scale;
                l0_.d2h_bcs(h_snap_pinned_ + hoff, lw.v_scale, sizes.kv_scale, nullptr); hoff += sizes.kv_scale;
            }
            if (complete_pool_bytes > 0) {
                l0_.d2h_bcs(h_snap_pinned_ + hoff, lw.idx_k_pool, complete_pool_bytes, nullptr); hoff += complete_pool_bytes;
            }
        }
    }
    if (sizes.has_mtp) {
        l0_.d2h_bcs(h_snap_pinned_ + hoff, mtp_layer_.k_cache, sizes.mtp_k, nullptr); hoff += sizes.mtp_k;
        l0_.d2h_bcs(h_snap_pinned_ + hoff, mtp_layer_.v_cache, sizes.mtp_v, nullptr); hoff += sizes.mtp_v;
        if (kv_scaled()) {
            l0_.d2h_bcs(h_snap_pinned_ + hoff, mtp_layer_.k_scale, sizes.mtp_kv_scale, nullptr); hoff += sizes.mtp_kv_scale;
            l0_.d2h_bcs(h_snap_pinned_ + hoff, mtp_layer_.v_scale, sizes.mtp_kv_scale, nullptr); hoff += sizes.mtp_kv_scale;
        }
        if (complete_pool_bytes > 0) {
            l0_.d2h_bcs(h_snap_pinned_ + hoff, mtp_layer_.idx_k_pool, complete_pool_bytes, nullptr); hoff += complete_pool_bytes;
        }
    }
    pending_snap_.active = true;
    pending_snap_.len = len;
    pending_snap_.has_mtp = sizes.has_mtp;
    pending_snap_.total_bytes = total_bytes;
    return true;
}

Q4RankSnapshot Qwen4Engine::finish_async_rank_snapshot() {
    if (!pending_snap_.active) throw std::runtime_error("finish_async_rank_snapshot: no active snapshot");
    const int len = pending_snap_.len;
    const bool has_mtp = pending_snap_.has_mtp;
    pending_snap_.active = false;
    pending_snap_.cache = nullptr;
    pending_snap_.tokens.clear();
    pending_snap_.images.clear();

    l0_.sync_bcs();

    const RankSnapshotSizes sizes(*this, len, has_mtp);
    const int n_layers = total_state_layers();
    const size_t pool_row_bytes = (size_t)cfg_.indexer_head_dim * 2;
    const size_t complete_pool_bytes = (size_t)(len / cfg_.indexer_compress_ratio) * pool_row_bytes;
    const size_t partial_pool_bytes = (len % cfg_.indexer_compress_ratio != 0) ? pool_row_bytes : 0;

    Q4RankSnapshot snap;
    snap.len = len;
    snap.has_mtp = sizes.has_mtp;
    snap.gdn_state_dtype = gdn_state_dtype_;
    snap.S_state.resize(n_layers);
    snap.conv_ring.resize(n_layers);
    snap.k_cache.resize(n_layers);
    snap.v_cache.resize(n_layers);
    if (kv_scaled()) {
        snap.k_scale.resize(n_layers);
        snap.v_scale.resize(n_layers);
    }
    if (sizes.k_sink > 0) snap.k_sink.resize(n_layers);
    if (sizes.v_sink > 0) snap.v_sink.resize(n_layers);
    snap.idx_raw_k_ring.resize(n_layers);
    snap.idx_k_pool.resize(n_layers);

    bool has_ple = false;
    for (int l = 0; l < n_layers; ++l) has_ple |= state_layer(l).has_ple;

    size_t hoff = 0;
    auto copy_out = [&](std::vector<uint8_t>& dst, size_t n) {
        dst.resize(n);
        if (n > 0) std::memcpy(dst.data(), h_snap_pinned_ + hoff, n);
        hoff += n;
    };

    if (has_ple) copy_out(snap.ple_conv_ring, sizes.ple);

    std::vector<std::vector<uint8_t>> partial_tails(n_layers);
    std::vector<uint8_t> mtp_partial_tail;
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (lw.is_linear) {
            copy_out(snap.S_state[l], sizes.state);
            copy_out(snap.conv_ring[l], sizes.conv);
        } else {
            copy_out(snap.idx_raw_k_ring[l], sizes.idx_ring);
            if (sizes.k_sink > 0) copy_out(snap.k_sink[l], sizes.k_sink);
            if (sizes.v_sink > 0) copy_out(snap.v_sink[l], sizes.v_sink);
            if (partial_pool_bytes > 0) copy_out(partial_tails[l], partial_pool_bytes);
        }
    }
    if (sizes.has_mtp) {
        copy_out(snap.mtp_idx_raw_k_ring, sizes.idx_ring);
        if (sizes.mtp_k_sink > 0) copy_out(snap.mtp_k_sink, sizes.mtp_k_sink);
        if (sizes.mtp_v_sink > 0) copy_out(snap.mtp_v_sink, sizes.mtp_v_sink);
        if (partial_pool_bytes > 0) copy_out(mtp_partial_tail, partial_pool_bytes);
    }

    const size_t blk_k       = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * k_row().data;
    const size_t blk_v       = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * v_row().data;
    const size_t blk_sc      = (size_t)Q4CowBuf::kBlockTokens * qsa_hkv_local_ * kv_scale_row();
    const size_t blk_pool    = (size_t)(Q4CowBuf::kBlockTokens / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim * 2;
    const size_t blk_mtp_k   = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * k_row().data;
    const size_t blk_mtp_v   = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * v_row().data;
    const size_t blk_mtp_sc  = (size_t)Q4CowBuf::kBlockTokens * cfg_.num_kv_heads * kv_scale_row();

    auto copy_cow = [&](Q4CowBuf& dst, size_t n, size_t blk_bytes) {
        dst.assign_flat(h_snap_pinned_ + hoff, n, blk_bytes);
        hoff += n;
    };
    auto copy_cow_pool = [&](Q4CowBuf& dst, const std::vector<uint8_t>& tail) {
        if (partial_pool_bytes == 0) {
            dst.assign_flat(h_snap_pinned_ + hoff, complete_pool_bytes, blk_pool);
            hoff += complete_pool_bytes;
        } else {
            std::vector<uint8_t> tmp(sizes.idx_pool);
            if (complete_pool_bytes > 0) {
                std::memcpy(tmp.data(), h_snap_pinned_ + hoff, complete_pool_bytes);
                hoff += complete_pool_bytes;
            }
            std::memcpy(tmp.data() + complete_pool_bytes, tail.data(), partial_pool_bytes);
            dst.assign_flat(tmp.data(), tmp.size(), blk_pool);
        }
    };

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (!lw.is_linear) {
            copy_cow(snap.k_cache[l], sizes.k, blk_k);
            copy_cow(snap.v_cache[l], sizes.v, blk_v);
            if (kv_scaled()) {
                copy_cow(snap.k_scale[l], sizes.kv_scale, blk_sc);
                copy_cow(snap.v_scale[l], sizes.kv_scale, blk_sc);
            }
            copy_cow_pool(snap.idx_k_pool[l], partial_tails[l]);
        }
    }
    if (sizes.has_mtp) {
        copy_cow(snap.mtp_k_cache, sizes.mtp_k, blk_mtp_k);
        copy_cow(snap.mtp_v_cache, sizes.mtp_v, blk_mtp_v);
        if (kv_scaled()) {
            copy_cow(snap.mtp_k_scale, sizes.mtp_kv_scale, blk_mtp_sc);
            copy_cow(snap.mtp_v_scale, sizes.mtp_kv_scale, blk_mtp_sc);
        }
        copy_cow_pool(snap.mtp_idx_k_pool, mtp_partial_tail);
    }
    return snap;
}

void Qwen4Engine::cancel_async_rank_snapshot() noexcept {
    if (!pending_snap_.active) return;
    pending_snap_.active = false;
    pending_snap_.cache = nullptr;
    pending_snap_.tokens.clear();
    pending_snap_.images.clear();
    try {
        if (!l0_.dma_fault_poisoned_) l0_.sync_bcs();
    } catch (...) {}
}

void Qwen4Engine::enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                             int split_len, std::vector<Qwen4ImageKey> images) {
    flush_async_prefix_entry();
    const int len = (int)tokens.size();
    if (len <= 0 || len > max_seq_) return;
    if (begin_async_rank_snapshot(len, include_mtp)) {
        pending_snap_.cache = &cache;
        pending_snap_.tokens = std::move(tokens);
        pending_snap_.split_len = split_len;
        pending_snap_.images = std::move(images);
        return;
    }
    auto entry = capture_prefix_entry(tokens, include_mtp);
    entry->split_len = split_len;
    entry->images = std::move(images);
    cache.put(std::move(entry));
}

void Qwen4Engine::flush_async_prefix_entry() {
    if (!pending_snap_.active || !pending_snap_.cache) return;
    Q4PrefixCache* cache = pending_snap_.cache;
    std::vector<int32_t> tokens = std::move(pending_snap_.tokens);
    const bool has_mtp = pending_snap_.has_mtp;
    const int split_len = pending_snap_.split_len;
    std::vector<Qwen4ImageKey> images = std::move(pending_snap_.images);
    try {
        auto entry = std::make_shared<Q4PrefixEntry>();
        entry->tokens = std::move(tokens);
        entry->has_mtp = has_mtp;
        entry->gdn_state_dtype = gdn_state_dtype_;
        entry->split_len = split_len;
        entry->images = std::move(images);
        entry->ranks.resize(1);
        entry->ranks[0] = finish_async_rank_snapshot();
        entry->recompute_bytes();
        cache->put(std::move(entry));
    } catch (...) {
        cancel_async_rank_snapshot();
    }
}

static uint64_t q4_hash_tokens(const int* tok_ids, int M) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < M; ++i) {
        h ^= (uint64_t)(uint32_t)tok_ids[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void Qwen4Engine::ensure_prefetch_stage() {
    if (h_emb_prefetch_ != nullptr) return;
    const size_t M = (size_t)max_batch_;
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t ple_dim = (size_t)cfg_.ple_embed_dim;
    h_emb_prefetch_ = static_cast<uint16_t*>(l0_.alloc_host(M * H * 2, 64));
    h_ple_prefetch_ = static_cast<uint16_t*>(l0_.alloc_host(M * ple_dim * 2, 64));
    h_pos_prefetch_ = static_cast<int*>(l0_.alloc_host(M * sizeof(int), 64));
}

void Qwen4Engine::prefetch_next_chunk(PrefillPrefetchHint hint, int M, bool is_verify, bool compute_lm_head) {
    if (hint.full_prompt == nullptr || hint.next_M <= max_decode_batch_ || hint.next_M > max_batch_ ||
        hint.next_pos0 < 0 || hint.next_pos0 > hint.full_prompt_len ||
        hint.next_M > hint.full_prompt_len - hint.next_pos0 ||
        is_verify || vision_ctx_.active() || compute_lm_head || tp_rank_ != 0 || pp_stage() ||
        M <= max_decode_batch_) {
        return;
    }
    try {
        ensure_prefetch_stage();
        const int dst_bank = active_stage_bank_ ^ 1;
        uint16_t* dst_emb = dst_bank ? h_emb_prefetch_ : h_emb_stage_;
        uint16_t* dst_ple = dst_bank ? h_ple_prefetch_ : h_ple_stage_;
        int*      dst_pos = dst_bank ? h_pos_prefetch_ : h_pos_stage_;
        const int* next_toks = hint.full_prompt + hint.next_pos0;
        bool ok = true;
        for (int m = 0; m < hint.next_M; ++m) {
            const int tid = next_toks[m];
            if (tid < 0 || tid >= cfg_.vocab_size) { ok = false; break; }
        }
        if (ok) {
            ngram_table_.gather_batch_with_embeds(hint.full_prompt, hint.next_pos0, hint.next_M, dst_ple,
                                                  h_embed_tokens_.data(), cfg_.hidden_size,
                                                  dst_emb, dst_pos);
            prefetch_ready_bank_ = dst_bank;
            prefetch_pos0_ = hint.next_pos0;
            prefetch_M_ = hint.next_M;
            prefetch_hash_ = q4_hash_tokens(next_toks, hint.next_M);
        } else {
            prefetch_ready_bank_ = -1;
        }
    } catch (...) {
        prefetch_ready_bank_ = -1;
    }
}

void Qwen4Engine::gather_host_inputs(const int* tok_ids, int pos0, int M, bool commit_hist) {
    check_not_poisoned();
    const HostScope prof(HostPhase::Gather);
    const bool use_vis = vision_ctx_.active();
    if (commit_hist && !use_vis && M > max_decode_batch_ && prefetch_ready_bank_ >= 0 &&
        prefetch_pos0_ == pos0 && prefetch_M_ == M &&
        prefetch_hash_ == q4_hash_tokens(tok_ids, M)) {
        if ((int)token_history_.size() < pos0 + M) token_history_.resize((size_t)(pos0 + M), cfg_.eos_token_id);
        std::memcpy(token_history_.data() + pos0, tok_ids, (size_t)M * sizeof(int));
        mrope_step_active_ = false;
        active_stage_bank_ = prefetch_ready_bank_;
        prefetch_ready_bank_ = -1;
        return;
    }
    active_stage_bank_ = 0;
    prefetch_ready_bank_ = -1;
    // Ensure token_history_ holds [0 .. pos0 + M - 1]
    if ((int)token_history_.size() < pos0 + M) token_history_.resize((size_t)(pos0 + M), cfg_.eos_token_id);
    mrope_step_active_ = use_vis;
    if (use_vis) mrope_pool_prev_ = vision_ctx_.rotary_position(pos0 & ~3);
    if (!use_vis && vision_ctx_.spans.empty() && M > max_decode_batch_) {
        for (int m = 0; m < M; ++m) {
            const int tid = tok_ids[m];
            if (tid < 0 || tid >= cfg_.vocab_size) throw std::runtime_error("Token ID out of range");
            token_history_[pos0 + m] = tid;
        }
        ngram_table_.gather_batch_with_embeds(token_history_.data(), pos0, M, h_ple_stage_,
                                              h_embed_tokens_.data(), cfg_.hidden_size,
                                              h_emb_stage_, h_pos_stage_);
        if (!commit_hist) {
            token_history_.resize((size_t)pos0);
        }
        return;
    }
    for (int m = 0; m < M; ++m) {
        int tid = tok_ids[m];
        if (tid < 0 || tid >= cfg_.vocab_size) throw std::runtime_error("Token ID out of range");
        int pos = pos0 + m;
        token_history_[pos] = tid;
        const uint16_t* src_emb = h_embed_tokens_.data() + (size_t)tid * cfg_.hidden_size;
        if (!vision_ctx_.spans.empty()) {
            for (const auto& sp : vision_ctx_.spans) {
                if (pos >= sp.prompt_pos && pos < sp.prompt_pos + sp.num_tokens && sp.embeds_bf16) {
                    src_emb = sp.embeds_bf16 + (size_t)(pos - sp.prompt_pos) * cfg_.hidden_size;
                    break;
                }
            }
        }
        std::memcpy(h_emb_stage_ + (size_t)m * cfg_.hidden_size,
                    src_emb,
                    (size_t)cfg_.hidden_size * 2);
        h_pos_stage_[m] = pos;
        if (use_vis) {
            const auto rp = vision_ctx_.rotary_position(pos);
            std::copy(rp.begin(), rp.end(), h_mrope_stage_ + m * 3);
        }
    }
    ngram_table_.gather_batch(token_history_.data(), pos0, M, h_ple_stage_);
    if (!commit_hist) {
        token_history_.resize((size_t)pos0);
    }
}

void Qwen4Engine::stage_commit_positions(const int* tok_ids, int pos0, int n_commit) {
    check_not_poisoned();
    l0_.wait_submission(commit_stage_seq_[active_slot_]); // previous deferred commit graph for this slot still reads its slice
    int* dst = h_commit_pos_stage_ + (size_t)active_slot_ * (size_t)max_decode_batch_;
    if ((int)token_history_.size() < pos0 + n_commit) {
        token_history_.resize((size_t)(pos0 + n_commit), cfg_.eos_token_id);
    }
    for (int m = 0; m < n_commit; ++m) {
        int tid = tok_ids[m];
        if (tid < 0 || tid >= cfg_.vocab_size) throw std::runtime_error("Token ID out of range");
        int pos = pos0 + m;
        token_history_[pos] = tid;
        dst[m] = pos;
    }
}

void Qwen4Engine::launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K, bool exact_m1) {
    if (exact_m1 && M > kQ4ExactVerifyRows) {
        // A row equals M = 1 on the <= 16-row paths below; wider batches run as <= 16-row slices.
        for (int g = 0; g < q4_exact_row_slices(M); ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(M, g);
            launch_bf16_linear(static_cast<uint16_t*>(x) + (size_t)sl.begin * K, w,
                               static_cast<uint16_t*>(out) + (size_t)sl.begin * N, sl.rows, N, K, true);
        }
        return;
    }
    static const bool disable_bf16_fast = env_flag_on("XE_NO_BF16_FAST");
    if (!disable_bf16_fast && M >= 1 && M <= minv_m_max_ && (K & 127) == 0) {
        if (N <= 128 && K >= 2048) {
            l0_.launch(k_bf16_gemv_s16_[M], (uint32_t)N, 1, 1, 256, 1, 1, x, w, out, N, K);
            return;
        }
        if (N <= 1024 && K >= 1024) {
            l0_.launch(k_bf16_gemv_s8_[M], (uint32_t)N, 1, 1, 128, 1, 1, x, w, out, N, K);
            return;
        }
    }
    static const int bf16_sn_max_m = []() {
        const char* v = std::getenv("XE_BF16_SMALLN_MAX_M");
        return v ? std::atoi(v) : kMsRows;
    }();
    if (!disable_bf16_fast && M > minv_m_max_ && M <= bf16_sn_max_m && minv_m_max_ >= 8 &&
        (K & 127) == 0 && ((N <= 128 && K >= 2048) || (N <= 1024 && K >= 1024))) {
        const bool use_s16 = (N <= 128 && K >= 2048);
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mr = std::min(8, M - r0);
            void* xr = static_cast<uint16_t*>(x) + (size_t)r0 * K;
            void* yr = static_cast<uint16_t*>(out) + (size_t)r0 * N;
            if (use_s16) {
                l0_.launch(k_bf16_gemv_s16_[mr], (uint32_t)N, 1, 1, 256, 1, 1, xr, w, yr, N, K);
            } else {
                l0_.launch(k_bf16_gemv_s8_[mr], (uint32_t)N, 1, 1, 128, 1, 1, xr, w, yr, N, K);
            }
        }
        return;
    }
    if (M <= 8 && (K & 127) == 0) {   // gemv_m reads 128-wide K blocks per subgroup
        l0_.launch(k_bf16_gemv_m_, (uint32_t)N, 1, 1, 64, 1, 1,
                   x, w, out, M, N, K);
    } else if (M > 8 && (K % 32) == 0) {
        static const bool no_bf16_v2 = (std::getenv("XE_NO_BF16_V2") && std::atoi(std::getenv("XE_NO_BF16_V2")) != 0);
        if (!no_bf16_v2 && k_bf16_gemm_v2_ != nullptr && M >= 128 && N > 512) {
            // 256M x 256N (Local=512, 4 M-SGs x 8 N-SGs, 64Mx32N/SG, panel_n=8): -43.6% on large N > 512 BF16 GEMMs.
            l0_.launch(k_bf16_gemm_v2_,
                       (uint32_t)((N + 255) / 256), (uint32_t)((M + 255) / 256), 1,
                       512u, 1, 1, x, w, out, M, N, K, 8);
        } else if (!no_bf16_v2 && k_bf16_gemm_v2_ != nullptr && M >= 1024 && N > 64 && N <= 128) {
            // 128M x 128N (Local=128, 2 M-SGs x 4 N-SGs, gx=1 -> 1x A read vs 2x in fast for N=96 GDN in_proj_ab_w).
            l0_.launch(k_bf16_gemm_v2_,
                       1u, (uint32_t)((M + 127) / 128), 1,
                       128u, 1, 1, x, w, out, M, N, K, 4);
        } else {
            l0_.launch(k_bf16_gemm_fast_, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                       x, w, out, M, N, K);
        }
    } else {
        l0_.launch(k_bf16_lin_, (uint32_t)((N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                   x, w, out, N, K);
    }
}

// PLE key / value projections (N = 8192 / 2048, K = 2048). launch_bf16_linear sends N > 1024 to qwen4_bf16_gemv_m
// (4 subgroups per row). XE_PLE_FAST_GEMV=1 (default) runs M = 1..8 on qwen4_bf16_gemv_s8_m{M} instead: one work-group
// of 8 subgroups per output row, any N, K % 128 == 0. Its per-row K order is the same for every M, so verify rows still
// equal serial rows; it is not gemv_m's order, so PLE output bits differ from XE_PLE_FAST_GEMV=0.
void Qwen4Engine::launch_ple_linear(void* x, void* w, void* out, int M, int N, int K, bool exact_m1) {
    if (exact_m1 && M > kMaxSingleVerifyM) {
        for (int g = 0; g < q4_exact_row_slices(M); ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(M, g);
            launch_ple_linear(static_cast<uint16_t*>(x) + (size_t)sl.begin * K, w,
                              static_cast<uint16_t*>(out) + (size_t)sl.begin * N, sl.rows, N, K, true);
        }
        return;
    }
    if (ple_fast_gemv_ && M >= 1 && M <= 8 && (K & 127) == 0) {
        l0_.launch(k_bf16_gemv_s8_[M], (uint32_t)N, 1, 1, 128, 1, 1, x, w, out, N, K);
        return;
    }
    if (exact_m1 && ple_fast_gemv_ && M > 8 && M <= kMaxSingleVerifyM && (K & 127) == 0) {
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mr = std::min(8, M - r0);
            void* xr = static_cast<uint16_t*>(x) + (size_t)r0 * K;
            void* yr = static_cast<uint16_t*>(out) + (size_t)r0 * N;
            l0_.launch(k_bf16_gemv_s8_[mr], (uint32_t)N, 1, 1, 128, 1, 1, xr, w, yr, N, K);
        }
        return;
    }
    launch_bf16_linear(x, w, out, M, N, K, exact_m1);
}

void Qwen4Engine::launch_ple_conv(void* gv, void* gvn, void* w, void* ring, void* hc, void* pos,
                                  int M, int C, int commit_ring, int commit_only) {
    if (!commit_only && M >= 2 && (C & 3) == 0) {
        const uint32_t nvec = (uint32_t)(C >> 2);
        l0_.launch(k_ple_conv_add_, (nvec + 255u) / 256u, (uint32_t)(M >= 16 ? (M + 15) / 16 : M), 1u, 256u, 1u, 1u,
                   gv, gvn, w, ring, hc, pos, M, C, commit_ring, commit_only);
        return;
    }
    l0_.launch(k_ple_conv_add_, (uint32_t)((C + 255) / 256), 1u, 1u, 256u, 1u, 1u,
               gv, gvn, w, ring, hc, pos, M, C, commit_ring, commit_only);
}

bool Qwen4Engine::linear_writes_actq8_d_xi8(const Q4Linear& lin, int M, void* x_prerot, bool exact_m1) const {
    if (M <= 8) return false;
    if (q4_is_i8_tier(lin)) return i8_tier_uses_w8a8_pre(lin, M) && x_prerot == nullptr;
    if (exact_m1) return false;
    if (lin.bits == 3) return true;
    if (lin.bits == 4) {
        if (use_xmx_dense_ && M <= 16 && (lin.N & 3) == 0 && (lin.K & 127) == 0 && lin.K <= 8192) return false;
        if (linear_takes_prerot(lin, M)) return false;
        return true;
    }
    return false;
}

void Qwen4Engine::launch_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot, bool exact_m1,
                                void* pre_xi8, void* pre_sx) {
    if (M > sx_rows_) {
        throw std::runtime_error("Fail-closed: launch_linear M=" + std::to_string(M) +
                                 " exceeds activation-scale scratch rows " + std::to_string(sx_rows_));
    }
    if (q4_is_i8_tier(lin)) {
        launch_i8_tier_linear(lin, x, out, M, x_prerot, pre_xi8, pre_sx);
        return;
    }
    if (exact_m1 && M > kMaxSingleVerifyM) {
        for (int g = 0; g < q4_exact_row_slices(M); ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(M, g);
            void* pr = x_prerot ? static_cast<void*>(static_cast<uint16_t*>(x_prerot) + (size_t)sl.begin * lin.K) : nullptr;
            launch_linear(lin, static_cast<uint16_t*>(x) + (size_t)sl.begin * lin.K,
                          static_cast<uint16_t*>(out) + (size_t)sl.begin * lin.N, sl.rows, pr, true);
        }
        return;
    }
    if (lin.bits == 16) {
        launch_bf16_linear(x, lin.bf16_w, out, M, lin.N, lin.K, exact_m1);
        return;
    }
    if (lin.bits == 8) {
        l0_.launch(k_i8_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                   x, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    // Single-slot verify M=9..16 bit-exact parity for paths without a native M<=16 M-invariant kernel
    // (XeBit3 and non-XMX XeBit4): slice into <=8-row decode chunks so every row matches M=1.
    // Note: default XeBit4 (use_xmx_dense_) already runs M-invariant m16_sk16/m16_sk4 in one launch below.
    if (exact_m1 && M > 8 && M <= kMaxSingleVerifyM &&
        (lin.bits == 3 || !(use_xmx_dense_ && (lin.N & 3) == 0 && (lin.K & 127) == 0 && lin.K <= 8192))) {
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mr = std::min(8, M - r0);
            void* xr = static_cast<uint16_t*>(x) + (size_t)r0 * lin.K;
            void* yr = static_cast<uint16_t*>(out) + (size_t)r0 * lin.N;
            void* pr = x_prerot ? static_cast<void*>(static_cast<uint16_t*>(x_prerot) + (size_t)r0 * lin.K) : nullptr;
            launch_linear(lin, xr, yr, mr, pr, false);
        }
        return;
    }
    void* signs = lin.signs ? lin.signs : signs_by_k_.at(lin.K);
    if (lin.bits == 3) {
        if (M == 1 && !use_dpas_m1_) {
            l0_.launch(k_x3_dec128_m1_, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
            return;
        }
        if (M <= 8) {
            l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int M2 = 2 * M, dump2 = 2;
            ze_kernel_handle_t k = (M2 <= 8) ? k_x3_dpas_m8_128_ : k_x3_dpas_m16_128_;
            l0_.launch(k, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
            return;
        }
        const bool has_pre_i8 = (pre_xi8 != nullptr && pre_sx != nullptr);
        void* xi8_in = has_pre_i8 ? pre_xi8 : d_xi8_;
        void* sx_in  = has_pre_i8 ? pre_sx  : d_sx_;
        if (!has_pre_i8) {
            l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        }
        static const bool disable_m256 = env_flag_on("XE_NO_M256_DPAS");
        if (!disable_m256 && k_x3_dpas_m256_ != nullptr && M > 64 && lin.N >= 256 &&
            (lin.N & 15) == 0 && (lin.K & 63) == 0) {
            const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
            const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
            const uint32_t lx = use_l512 ? 512u : 256u;
            const int m_tile = use_l512 ? 256 : 128;
            const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
            l0_.launch(k_x3_dpas_m256_, gx, gy, 1, lx, 1, 1,
                       xi8_in, lin.q_pack, lin.u_pack, sx_in, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            return;
        }
        ze_kernel_handle_t k; int sg_m, wg_n; bool sk4 = (M <= 32);
        if (M <= 16)            { k = k_x3_dpas_m16_128_; sg_m = 16;  wg_n = 2; }
        else if (M <= 32)       { k = k_x3_dpas_m32_;     sg_m = 32;  wg_n = 2; }
        else if (M <= 64)       { k = k_x3_dpas_m64_;     sg_m = 64;  wg_n = 16; }
        else if (lin.N <= 5120) { k = k_x3_dpas_m128_wg8_;sg_m = 128; wg_n = 8; }
        else                    { k = k_x3_dpas_m128_;    sg_m = 128; wg_n = 16; }
        uint32_t lx = sk4 ? 128u : (uint32_t)(wg_n * 16);
        int dump0 = 0;
        l0_.launch(k, (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16)), (uint32_t)((M + sg_m - 1) / sg_m), 1, lx, 1, 1,
                   xi8_in, lin.q_pack, lin.u_pack, sx_in, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
        return;
    }

    // XeBit4 (bits == 4)
    if (use_xmx_dense_ && M >= 1 && M <= 16 && (lin.N & 3) == 0 && (lin.K & 127) == 0 && lin.K <= 8192) {
        void* xr = x_prerot;
        if (!xr) {
            l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                       x, signs, d_dense_x_rot_, lin.K);
            xr = d_dense_x_rot_;
        }
        const bool use_sk16 = (lin.N <= 4096 && lin.K >= 2048);
        if (M == 1) {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m1_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m1_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        } else if (M <= 4) {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m4_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m4_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        } else if (M <= 8) {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m8_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m8_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        } else {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m16_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m16_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        }
        return;
    }
    if (linear_takes_prerot(lin, M)) {
        void* xr = x_prerot;
        if (!xr) {
            l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                       x, signs, d_dense_x_rot_, lin.K);
            xr = d_dense_x_rot_;
        }
        static const bool disable_dec_hiocc = env_flag_on("XE_NO_DEC_HIOCC");
        if (!disable_dec_hiocc && lin.N <= 4096 && lin.K >= 2048) {
            l0_.launch(k_x4_dec_prerot_s16_[M], (uint32_t)((lin.N + 15) / 16), 1, 1, 256, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        } else if (!disable_dec_hiocc && lin.K >= 1024) {
            l0_.launch(k_x4_dec_prerot_s8_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        } else {
            l0_.launch(k_x4_dec_prerot_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 64, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        }
        return;
    }
    if (M <= 8 && !use_dpas_m1_) {
        l0_.launch(k_dec128_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                   x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        return;
    }
    if (M <= 8) {
        // W4A16 16-bit balanced digit-split DPAS (128-GRF, exact M-invariant!)
        l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        int M2 = 2 * M, dump2 = 2;
        ze_kernel_handle_t k = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
        l0_.launch(k, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        return;
    }
    // Prefill M > 8: single-pass W4A8 XMX DPAS (reuses caller-provided pre-quantized INT8/Sx when available)!
    const bool has_pre_i8 = (pre_xi8 != nullptr && pre_sx != nullptr);
    void* xi8_in = has_pre_i8 ? pre_xi8 : d_xi8_;
    void* sx_in  = has_pre_i8 ? pre_sx  : d_sx_;
    if (!has_pre_i8) {
        l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
    }
    static const bool disable_m256 = env_flag_on("XE_NO_M256_DPAS");
    if (!disable_m256 && k_dpas_m256_ != nullptr && M > 64 && lin.N >= 256 &&
        (lin.N & 15) == 0 && (lin.K & 63) == 0) {
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
        const uint32_t lx = use_l512 ? 512u : 256u;
        const int m_tile = use_l512 ? 256 : 128;
        const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_dpas_m256_, gx, gy, 1, lx, 1, 1,
                   xi8_in, lin.q_pack, lin.u_pack, sx_in, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
        return;
    }
    ze_kernel_handle_t k; int sg_m, wg_n; bool sk4 = (M <= 32);
    if (M <= 16)            { k = k_dpas_m16_sk4_128_; sg_m = 16;  wg_n = 2; }
    else if (M <= 32)       { k = k_dpas_m32_sk4_;     sg_m = 32;  wg_n = 2; }
    else if (M <= 64)       { k = k_dpas_m64_;         sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k = k_dpas_m128_wg8_;    sg_m = 128; wg_n = 8; }
    else                    { k = k_dpas_m128_;        sg_m = 128; wg_n = 16; }
    uint32_t lx = sk4 ? 128u : (uint32_t)(wg_n * 16);
    int dump0 = 0;
    l0_.launch(k, (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16)), (uint32_t)((M + sg_m - 1) / sg_m), 1, lx, 1, 1,
               xi8_in, lin.q_pack, lin.u_pack, sx_in, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
}

// W8A16 INT8 tier dense projection (int8_g128 / int8_had128). Activations stay BF16 end to end.
//   M <= 16: the M-invariant 128-GRF decode GEMV (rows past M read as zero, so verify rows equal M = 1).
//   M > 16:  qwen4_i8_g128_prefill (64x64 tile, the decode kernel's per-group DPAS chain), or for
//            int8_had128 qwen4_i8_gemm_xmx_fast, which reads the very same [N, K] + [N] storage with the
//            same single k-ascending DPAS chain as qwen4_i8_row_decode.
// int8_had128 feeds FWHT128(signs * x). A producer that already rotated this activation with the same
// signs and K (launch_moe's shared-expert prerot) hands it in as x_prerot and the rotation is skipped;
// int8_g128 never takes a rotated input, so x_prerot is ignored there.
bool Qwen4Engine::i8_tier_uses_w8a8_pre(const Q4Linear& lin, int M) const {
    if (!q4_is_i8_tier(lin)) return false;
    const i8tiers::Meta meta{lin.group_size, lin.had_block};
    if (!i8tiers::i8_is_had128(meta)) return false;
    const int i8_dec_max = std::max(16, step_decode_rows_);
    static const bool force_bf16_pre = (std::getenv("XE_I8_PREFILL_BF16") != nullptr &&
                                        std::string(std::getenv("XE_I8_PREFILL_BF16")) == "1");
    return (M > i8_dec_max && !force_bf16_pre && (lin.K & 63) == 0 &&
            k_i8_row_w8a8_pre_ != nullptr && k_actq8_rows_ != nullptr);
}

void Qwen4Engine::launch_i8_tier_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot,
                                        void* pre_xi8, void* pre_sx) {
    const i8tiers::Meta meta{lin.group_size, lin.had_block};
    if (!i8tiers::i8_is_known(meta)) {
        throw std::runtime_error("Fail-closed: INT8 tier projection carries tags (group_size=" +
                                 std::to_string(lin.group_size) + ", had_block=" + std::to_string(lin.had_block) + ")");
    }
    if (M < 1 || M > max_batch_) throw std::runtime_error("Qwen4Engine::launch_i8_tier_linear M out of range");
    if (lin.K <= 0 || lin.K % i8tiers::kGroup != 0 || lin.N <= 0 || lin.N % i8tiers::kColTile != 0) {
        throw std::runtime_error("Fail-closed: INT8 tier projection needs K % 128 == 0 and N % 16 == 0 (K=" +
                                 std::to_string(lin.K) + ", N=" + std::to_string(lin.N) + ")");
    }
    // The rotation/activation scratch (d_i8_x_rot_, d_xi8_, d_dense_x_rot_) is sized for the widest projection
    // input of this checkpoint: max(4*H, GDN value dim, QSA q dim, H) = 8192 for Qwen4-35B-A3B, 10240 for
    // Flash-Next. The INT8 tier kernels themselves take K at runtime (K % 128 == 0, checked above).
    const int k_envelope = std::max({cfg_.hc_dim(), cfg_.gdn_v_dim(), cfg_.qsa_q_dim(), cfg_.hidden_size});
    if (lin.K > k_envelope) {
        throw std::runtime_error("Fail-closed: INT8 tier projection K " + std::to_string(lin.K) +
                                 " exceeds the activation scratch envelope " + std::to_string(k_envelope));
    }
    const bool had = i8tiers::i8_is_had128(meta);
    const int i8_dec_max = std::max(16, step_decode_rows_);
    if (i8_tier_uses_w8a8_pre(lin, M)) {
        // Wave 2B-2 + Track A3: W8A8 native INT8 DPAS (314 TOPS peak, 2x BF16!) on FWHT128-rotated dense activations.
        // When (pre_xi8, pre_sx) is supplied or x_prerot == d_xi8_, skip redundant FWHT128 + actq8.
        void* xi8_in = d_xi8_;
        void* sx_in  = d_sx_;
        if (pre_xi8 != nullptr && pre_sx != nullptr) {
            xi8_in = pre_xi8;
            sx_in  = pre_sx;
        } else if (x_prerot == d_xi8_) {
            // Already quantized in d_xi8_ / d_sx_
        } else if (x_prerot) {
            l0_.launch(k_actq8_rows_, (uint32_t)M, 1, 1, 256, 1, 1, x_prerot, d_xi8_, d_sx_, lin.K);
        } else {
            l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1,
                       x, lin.signs ? lin.signs : signs_by_k_.at(lin.K), d_xi8_, d_sx_, lin.K);
        }
        // 256M x 256N tile per 512-thread WG (32 SGs: 4 M-SGs x 8 N-SGs, 0 barriers, 4x L1 W sharing) for M >= 256;
        // falls back to 128M x 256N (Local=256) for small M < 256.
        static const bool force_l256 = (std::getenv("XE_W8A8_L256") != nullptr &&
                                        std::string(std::getenv("XE_W8A8_L256")) == "1");
        const uint32_t lsz = (!force_l256 && M >= 256) ? 512u : 256u;
        const int m_tile = (int)(lsz >> 1);
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256), gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_i8_row_w8a8_pre_, gx, gy, 1, lsz, 1, 1, xi8_in, sx_in, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    void* xr = (had && x_prerot) ? x_prerot : x;
    if (had && !x_prerot) {
        xr = d_i8_x_rot_;   // [max_batch_, 8192] BF16
        l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                   x, lin.signs ? lin.signs : signs_by_k_.at(lin.K), xr, lin.K);
    }
    if (M <= i8_dec_max) {
        const uint32_t gy = (uint32_t)((M + 7) / 8);
        if (had) {
            static const bool no_i8_fast_dec = (std::getenv("XE_NO_I8_FAST_DEC") != nullptr &&
                                                std::atoi(std::getenv("XE_NO_I8_FAST_DEC")) != 0);
            if (k_i8_row_dec_pf_ != nullptr && i8_dec_ks_ > 0) {
                // Every N runs the pipelined kernel. KS comes from (N, K) only, never from M: KS = 1 (N >= 4096)
                // is nosplit's arithmetic, KS = 8 is qwen4_i8_row_decode's (XE_NO_I8_DEC_PF=1 runs both controls).
                const int ks = i8tiers::i8_dec_pf_ks(lin.N, lin.K, i8_dec_ks_, !no_i8_fast_dec);
                const int cols = 16 * (8 / ks);
                const uint32_t gx = (uint32_t)((lin.N + cols - 1) / cols);
                l0_.launch(k_i8_row_dec_pf_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K,
                           ks, i8_dec_pfd_);
            } else if (!no_i8_fast_dec && lin.N >= i8tiers::kDecWideN && k_i8_row_dec_nosplit_ != nullptr) {
                const uint32_t gx = (uint32_t)((lin.N + 127) / 128);
                l0_.launch(k_i8_row_dec_nosplit_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
            } else {
                const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
                l0_.launch(k_i8_row_dec_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
            }
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            l0_.launch(k_i8_g128_dec_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        }
        return;
    }
    const uint32_t gx = (uint32_t)((lin.N + 127) / 128), gy = (uint32_t)((M + 63) / 64);
    if (had) l0_.launch(k_i8_row_pre_,  gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
    else     l0_.launch(k_i8_g128_pre_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
}

void* Qwen4Engine::launch_hc(const Q4HyperConn& hc, void* hc_state, void* prev_blk, void* prev_inj,
                             bool has_prev, void* mixed_out, void* inj_out, int M, bool ar_in,
                             void* rot_out, void* rot_signs, bool exact_m1) {
    if (exact_m1 && M > kMaxSingleVerifyM) {
        // Wider than one exact pass: <= 16-row slices, each on the exact path of its width.
        if (ar_in) throw std::runtime_error("Fail-closed: fused TP all-reduce HC cannot be sliced (M=" + std::to_string(M) + ")");
        const int H = cfg_.hidden_size;
        bool all_rot = (rot_out != nullptr && rot_signs != nullptr);
        for (int g = 0; g < q4_exact_row_slices(M); ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(M, g);
            const size_t r0 = (size_t)sl.begin;
            void* hs = static_cast<uint16_t*>(hc_state) + r0 * (4 * H);
            void* pb = prev_blk ? static_cast<void*>(static_cast<uint16_t*>(prev_blk) + r0 * H) : nullptr;
            void* pi = prev_inj ? static_cast<void*>(static_cast<float*>(prev_inj) + r0 * 4) : nullptr;
            void* mo = static_cast<uint16_t*>(mixed_out) + r0 * H;
            void* io = inj_out ? static_cast<void*>(static_cast<float*>(inj_out) + r0 * 4) : nullptr;
            void* ro = rot_out ? static_cast<void*>(static_cast<uint16_t*>(rot_out) + r0 * H) : nullptr;
            if (!launch_hc(hc, hs, pb, pi, has_prev, mo, io, sl.rows, false, ro, rot_signs, true)) all_rot = false;
        }
        return all_rot ? rot_out : nullptr;
    }
    const bool m16_sp = exact_m1 && M > 8 && M <= kMaxSingleVerifyM && hc_m16_single_pass_ok(hc);
    if (exact_m1 && M > 8 && M <= kMaxSingleVerifyM && !ar_in && !m16_sp) {
        // Fallback when M=9..16 single-pass HC is disabled (XE_NO_M16_SINGLE_PASS=1) or ineligible:
        // two <=8-row slices keep M=9..16 single-slot verify 0-ULP bit-exact with M=1 decode HC.
        const int H = cfg_.hidden_size;
        bool all_rot = (rot_out != nullptr && rot_signs != nullptr);
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mr = std::min(8, M - r0);
            void* hs = static_cast<uint16_t*>(hc_state) + (size_t)r0 * (4 * H);
            void* pb = prev_blk ? static_cast<void*>(static_cast<uint16_t*>(prev_blk) + (size_t)r0 * H) : nullptr;
            void* pi = prev_inj ? static_cast<void*>(static_cast<float*>(prev_inj) + (size_t)r0 * 4) : nullptr;
            void* mo = static_cast<uint16_t*>(mixed_out) + (size_t)r0 * H;
            void* io = inj_out ? static_cast<void*>(static_cast<float*>(inj_out) + (size_t)r0 * 4) : nullptr;
            void* ro = rot_out ? static_cast<void*>(static_cast<uint16_t*>(rot_out) + (size_t)r0 * H) : nullptr;
            void* got = launch_hc(hc, hs, pb, pi, has_prev, mo, io, mr, false, ro, rot_signs, false);
            if (!got) all_rot = false;
        }
        return all_rot ? rot_out : nullptr;
    }
    int hp = has_prev ? 1 : 0;
    int hi = (hc.inject_w != nullptr && inj_out != nullptr) ? 1 : 0;
    // The fused HC paths below read the runtime row-INT8 VNNI layout; a checkpoint INT8 tier
    // (q4_is_i8_tier) takes the generic path through launch_linear instead.
    // Fused HC geometry. The BF16 3-kernel path and the W8A16 decode/prefill kernels take H and 4H as runtime
    // values (K loops, stream tile counts, split-K scratch and arrival counters all derive from them); their only
    // fixed width is hc_lowrank = 256 or 320 (K_lr is a launch argument of the two up kernels). qwen4_hc_comb_norm_inj_bf16 runs one uint4 per thread (H/8 threads) for
    // H % 128 == 0, H <= 4096. Anything else takes the generic launch chain at the end of this function.
    const bool hc_fused = ((cfg_.hidden_size & 127) == 0 && cfg_.hidden_size <= 4096 && (cfg_.hc_lowrank == 256 || cfg_.hc_lowrank == 320));
    // The W8A8 (actq8) / VNNI-q8 family and the TP fused all-reduce HC are hand-scheduled for 4H = 8192 (H = 2048,
    // 256 uint4 chunks per stream, 64 VNNI tiles per stream) and stay specialised to it.
    const bool hc_std = (cfg_.hidden_size == 2048 && cfg_.hc_lowrank == 256);
    const uint32_t hc_thr = (uint32_t)(hc_fused ? cfg_.hidden_size / 8 : 256);   // comb_norm_inj local size
    const bool w8a16_dec = (use_w8a16_hc_ && k_hc_down_w8a16_dec_sk_ != nullptr && k_hc_up_w8a16_dec_f_ != nullptr);
    const bool w8a16_pre = (use_w8a16_hc_ && k_hc_down_w8a16_pre_ != nullptr && k_hc_up_w8a16_pre_ != nullptr);
    const bool dec_i8 = ((M <= 8 && q4_is_vnni_row_i8(hc.down_proj) && q4_is_vnni_row_i8(hc.up_proj) &&
                          (w8a16_dec ? hc_fused : hc_std)) ||
                         m16_sp);
    if (ar_in && !(dec_i8 && has_prev && prev_blk && tp_size_ > 1 && (M <= 8 || (m16_sp && hc_std)))) {
        throw std::runtime_error("Fail-closed: fused TP all-reduce needs INT8 decode HC with previous block");
    }
    if (dec_i8) {
        // W8A16 VNNI Decode HC (default): lossless BF16 activations x per-row INT8 weights (0 extra VRAM,
        // 2x less HC bandwidth than BF16, Split-K4 L2 handoff + fused rot_out + fused TP=2 all-reduce).
        const bool w8a16 = w8a16_dec;
        if (ar_in) {
            if (tp_peer_p2p_) {
                // W8A16 HC reads only the BF16 d_hc_norm_: null INT8 outputs skip the actq8 pass (as on the host path).
                void* ni_arg = w8a16 ? nullptr : d_hc_norm_i8_;
                void* sx_arg = w8a16 ? nullptr : d_hc_norm_sx_;
                l0_.launch(k_hc_comb_norm_q8_inj_ar_, 4u, (uint32_t)M, 1, 256, 1, 1,
                           hc_state, prev_blk, prev_inj ? prev_inj : d_dummy_,
                           hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, ni_arg, sx_arg,
                           d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps,
                           d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                           tp_rank_, tp_size_, tp_slot_stride_, tp_p2p_posted_flag_);
            } else {
                if (w8a16 && k_hc_comb_norm_inj_ar_host_ != nullptr) {
                    // 4-WG parallel Host-USM fused AR + W8A16 HC combine/norm/inj (Grid=(4, M, 1))
                    l0_.launch(k_hc_comb_norm_inj_ar_host_, 4u, (uint32_t)M, 1, 256, 1, 1,
                               hc_state, prev_blk, prev_inj ? prev_inj : d_dummy_,
                               hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_,
                               d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps,
                               h_tp_recv_, h_tp_flags_, d_tp_epoch_, d_tp_err_,
                               tp_rank_, tp_size_, tp_slot_stride_);
                } else {
                    // Legacy 1-WG Host-USM fused AR + W8A8 actq8 HC
                    void* ni_arg = w8a16 ? nullptr : d_hc_norm_i8_;
                    void* sx_arg = w8a16 ? nullptr : d_hc_norm_sx_;
                    l0_.launch(k_hc_comb_norm_q8_inj_ar_host_, 1u, (uint32_t)M, 1, 256, 1, 1,
                               hc_state, prev_blk, prev_inj ? prev_inj : d_dummy_,
                               hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, ni_arg, sx_arg,
                               d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps,
                               h_tp_recv_, h_tp_flags_, d_tp_epoch_, d_tp_err_,
                               tp_rank_, tp_size_, tp_slot_stride_);
                }
            }
        } else if (w8a16) {
            l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)M, 1, hc_thr, 1, 1,
                       hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                       hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_partial_inj_,
                       cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps, M);
        } else {
            l0_.launch(k_hc_comb_norm_q8_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                       hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_,
                       d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        }
        void* ep_bump = (ar_in && tp_peer_p2p_) ? d_tp_epoch_ : nullptr;
        if (w8a16) {
            const int n_dn = hc.down_proj.N / 16;
            void* up_cnt = static_cast<uint32_t*>(d_hc_cnt_) + cfg_.hc_lowrank / 16;
            const bool rot = (rot_out != nullptr && rot_signs != nullptr && (cfg_.hidden_size & 127) == 0);
            static const bool force_hc_sk8 = (std::getenv("XE_HC_SK8") != nullptr &&
                                              std::atoi(std::getenv("XE_HC_SK8")) != 0);
            if (m16_sp) {
                l0_.launch(k_hc_down_w8a16_dec_sk4_m16_, (uint32_t)(4 * n_dn), 1, 1, 128, 1, 1,
                           d_hc_norm_, hc.down_proj.q_pack, d_hc_partial_inj_, d_hc_dn_part_,
                           hi ? inj_out : d_dummy_, M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump);
                l0_.launch(k_hc_up_w8a16_dec_fast_sk4_m16_, (uint32_t)(cfg_.hidden_size / 32), 1, 1, 128, 1, 1,
                           d_hc_dn_part_, hc.down_proj.d_row, hc.up_proj.q_pack, hc.up_proj.d_row,
                           d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                           rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
            } else if (!force_hc_sk8 && k_hc_down_w8a16_dec_sk4_ != nullptr &&
                k_hc_down_sk4_reduce_ != nullptr && k_hc_up_w8a16_dec_fast_ != nullptr &&
                ((hc.down_proj.K >> 5) & 3) == 0 && (cfg_.hidden_size & 31) == 0) {
                l0_.launch(k_hc_down_w8a16_dec_sk4_, (uint32_t)(4 * n_dn), 1, 1, 128, 1, 1,
                           d_hc_norm_, hc.down_proj.q_pack, d_hc_partial_inj_, d_hc_dn_part_,
                           hi ? inj_out : d_dummy_, M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump);
                if (M == 1 && k_hc_up_w8a16_dec_fast_sk4_m1_ != nullptr) {
                    l0_.launch(k_hc_up_w8a16_dec_fast_sk4_m1_, (uint32_t)(cfg_.hidden_size / 32), 1, 1, 128, 1, 1,
                               d_hc_dn_part_, hc.down_proj.d_row, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mixed_out, cfg_.hidden_size,
                               rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
                } else if (M > 1 && k_hc_up_w8a16_dec_fast_sk4_m8_ != nullptr && !no_hc_sk4_m8_) {
                    l0_.launch(k_hc_up_w8a16_dec_fast_sk4_m8_, (uint32_t)(cfg_.hidden_size / 32), 1, 1, 128, 1, 1,
                               d_hc_dn_part_, hc.down_proj.d_row, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                               rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
                } else {
                    l0_.launch(k_hc_down_sk4_reduce_, (uint32_t)M, 1, 1, 64, 1, 1,
                               d_hc_dn_part_, hc.down_proj.d_row, d_hc_lr_, cfg_.hc_lowrank);
                    l0_.launch(k_hc_up_w8a16_dec_fast_, (uint32_t)(cfg_.hidden_size / 32), 1, 1, 128, 1, 1,
                               d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                               rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
                }
            } else if (k_hc_down_w8a16_dec_sk8_ != nullptr && k_hc_up_w8a16_dec_f_sk8_m1_ != nullptr &&
                       k_hc_down_sk8_reduce_ != nullptr && ((hc.down_proj.K >> 5) & 7) == 0) {
                l0_.launch(k_hc_down_w8a16_dec_sk8_, (uint32_t)(8 * n_dn), 1, 1, 256, 1, 1,
                           d_hc_norm_, hc.down_proj.q_pack, d_hc_partial_inj_, d_hc_dn_part_,
                           hi ? inj_out : d_dummy_, M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump);
                if (M == 1) {
                    l0_.launch(k_hc_up_w8a16_dec_f_sk8_m1_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                               d_hc_dn_part_, hc.down_proj.d_row, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mixed_out, cfg_.hidden_size,
                               rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
                } else {
                    l0_.launch(k_hc_down_sk8_reduce_, (uint32_t)M, 1, 1, 64, 1, 1,
                               d_hc_dn_part_, hc.down_proj.d_row, d_hc_lr_, cfg_.hc_lowrank);
                    l0_.launch(k_hc_up_w8a16_dec_f_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                               d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                               rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
                }
            } else {
                l0_.launch(k_hc_down_w8a16_dec_sk_, (uint32_t)(4 * n_dn), 1, 1, 256, 1, 1,
                           d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                           d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                           M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump, d_hc_dn_part_, d_hc_cnt_);
                l0_.launch(k_hc_up_w8a16_dec_f_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                           d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                           d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                           rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt, cfg_.hc_lowrank);
            }
            return rot ? rot_out : nullptr;
        }
        if (hc_fast_) {
            const int n_dn = hc.down_proj.N / 16;
            void* up_cnt = static_cast<uint32_t*>(d_hc_cnt_) + cfg_.hc_lowrank / 16;
            const bool rot = (rot_out != nullptr && rot_signs != nullptr && (cfg_.hidden_size & 127) == 0);
            l0_.launch(k_hc_down_vnni_dec_sk_, (uint32_t)(4 * n_dn), 1, 1, 256, 1, 1,
                       d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                       d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                       M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump, d_hc_dn_part_, d_hc_cnt_);
            l0_.launch(k_hc_up_vnni_dec_f_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                       d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                       d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                       rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt);
            return rot ? rot_out : nullptr;
        }
        l0_.launch(k_hc_down_vnni_dec_, (uint32_t)(hc.down_proj.N / 16), 1, 1, 256, 1, 1,
                   d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                   d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                   M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump);
        l0_.launch(k_hc_up_vnni_dec_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                   d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                   d_hc_norm_, mixed_out, M, cfg_.hidden_size);
        return nullptr;
    }
    if (M <= 8 && hc.down_proj.bits == 16 && hc.up_proj.bits == 16 && hc_fused) {
        // Ultra-fast 3-kernel Fused HC (eliminates 160 launches/token + d_hc_up_ DRAM traffic!)
        l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)M, 1, hc_thr, 1, 1,
                   hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                   hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_partial_inj_,
                   cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps, M);
        l0_.launch(k_hc_down_silu_inj_, (uint32_t)hc.down_proj.N, 1, 1, 64, 1, 1,
                   d_hc_norm_, hc.down_proj.bf16_w, d_hc_partial_inj_, d_hc_lr_,
                   hi ? inj_out : d_dummy_, M, hc.down_proj.N, hc.down_proj.K, hi);
        l0_.launch(k_hc_up_mix_fused_, (uint32_t)((cfg_.hidden_size + 15) / 16), 1, 1, 64, 1, 1,
                   d_hc_lr_, hc.up_proj.bf16_w, d_hc_norm_, mixed_out, M, cfg_.hidden_size, cfg_.hc_lowrank);
        return nullptr;
    }
    if (M > 8 && q4_is_vnni_row_i8(hc.down_proj) && q4_is_vnni_row_i8(hc.up_proj) && (w8a16_pre ? hc_fused : hc_std)) {
        if (w8a16_pre) {
            const int H = cfg_.hidden_size;
            // Rows per sub-chunk: keep hc_state + d_hc_norm_ within a 24 MiB L2 between comb_norm, down and up.
            // H = 2048 -> 1024 rows (16 MiB d_hc_norm_), H = 2560 -> 512 rows (10 + 10 MiB = 20 MiB < 24 MiB L2).
            // XE_HC_PRE_M_SUB overrides cleanly for A/B.
            static const int hc_m_sub_env = []() {
                const char* v = std::getenv("XE_HC_PRE_M_SUB");
                return v ? std::max(64, std::atoi(v) & ~63) : 0;
            }();
            const int hc_m_sub = (hc_m_sub_env > 0) ? hc_m_sub_env : ((H > 2048) ? 512 : 1024);
            const int m_sub = (M > hc_m_sub) ? hc_m_sub : M;
            // XE_HC_W8A8: hn and Y_lr quantized to INT8 and both projections on INT8 DPAS (lossy, no weight
            // unpack). qwen4_hc_lr_actq8 supports both K_lr = 256 (Qwen4-35B) and K_lr = 320 (Flash-Next).
            const bool w8a8 = use_hc_w8a8_pre_ && (cfg_.hc_lowrank == 256 || cfg_.hc_lowrank == 320);
            if (w8a8 && (k_hc_norm_q8_pre_ == nullptr || k_hc_down_w8a8_pre_ == nullptr || k_hc_up_w8a8_pre_ == nullptr)) {
                throw std::runtime_error("Fail-closed: XE_HC_W8A8 needs qwen4_hc_{norm_actq8,down_w8a8,up_w8a8}_pre, missing from the loaded qwen4_i8_tiers pack");
            }
            // 4 tokens per comb_norm WG: the norm and inject weights are loaded once for the 4 of them.
            const int comb_tpw = (H >= 512) ? 4 : 1;
            for (int m_off = 0; m_off < M; m_off += m_sub) {
                const int ms = std::min(m_sub, M - m_off);
                void* hs_s   = static_cast<uint16_t*>(hc_state) + (size_t)m_off * (4 * H);
                void* pb_s   = prev_blk ? (void*)(static_cast<uint16_t*>(prev_blk) + (size_t)m_off * H) : d_dummy_;
                void* pi_s   = prev_inj ? (void*)(static_cast<float*>(prev_inj) + (size_t)m_off * 4) : d_dummy_;
                void* mo_s   = static_cast<uint16_t*>(mixed_out) + (size_t)m_off * H;
                void* io_s   = (hi && inj_out) ? (void*)(static_cast<float*>(inj_out) + (size_t)m_off * 4) : d_dummy_;
                l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)((ms + comb_tpw - 1) / comb_tpw), 1, hc_thr, 1, 1,
                           hs_s, pb_s, pi_s, hc.hc_norm, hi ? hc.inject_w : d_dummy_,
                           d_hc_norm_, d_hc_partial_inj_, H, hp, hi, cfg_.rms_norm_eps, ms);
                if (w8a8) {
                    l0_.launch(k_hc_norm_q8_pre_, 4u, (uint32_t)ms, 1, (uint32_t)(H / 8), 1, 1,
                               d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_, H);
                    l0_.launch(k_hc_down_w8a8_pre_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 256, 1, 1,
                               d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                               d_hc_partial_inj_, d_hc_lr_, io_s,
                               ms, hc.down_proj.N, hc.down_proj.K, hi);
                    l0_.launch(k_hc_lr_actq8_, (uint32_t)((ms + 7) / 8), 1, 1, 128, 1, 1,
                               d_hc_lr_, d_hc_lr_i8_, d_hc_lr_sx_, ms, cfg_.hc_lowrank);
                    l0_.launch(k_hc_up_w8a8_pre_, (uint32_t)((H + 63) / 64), (uint32_t)((ms + 63) / 64), 1, 64, 1, 1,
                               d_hc_lr_i8_, d_hc_lr_sx_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mo_s, ms, H, cfg_.hc_lowrank);
                    continue;
                }
                static const int hc_s16_max_m = []() {
                    const char* v = std::getenv("XE_HC_PRE_S16_MAX_M");
                    return v ? std::atoi(v) : 192;
                }();
                static const bool no_hc_pre_v2 = env_flag_on("XE_NO_HC_PRE_V2");
                static const int hc_down_n64_env = []() {
                    const char* v = std::getenv("XE_HC_DOWN_N64");
                    return v ? std::atoi(v) : -1;
                }();
                // 32M x 64N 128-GRF kernel eliminates WG-2 50% tail waste on N = 320 (5 full WGs, 64 threads/Xe-core).
                const bool use_hc_down_n64 =
                    !no_hc_pre_v2 && k_hc_down_w8a16_pre_n64_ != nullptr && hc.down_proj.N >= 64 &&
                    ((hc_down_n64_env > 0) || (hc_down_n64_env < 0 && (hc.down_proj.N & 127) != 0));
                if (ms <= hc_s16_max_m && k_hc_down_w8a16_pre_s16_ != nullptr) {
                    l0_.launch(k_hc_down_w8a16_pre_s16_, (uint32_t)((hc.down_proj.N + 15) / 16), (uint32_t)((ms + 7) / 8), 1, 64, 1, 1,
                               d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                               d_hc_partial_inj_, d_hc_lr_, io_s,
                               ms, hc.down_proj.N, hc.down_proj.K, hi);
                } else if (use_hc_down_n64) {
                    l0_.launch(k_hc_down_w8a16_pre_n64_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 256, 1, 1,
                               d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                               d_hc_partial_inj_, d_hc_lr_, io_s,
                               ms, hc.down_proj.N, hc.down_proj.K, hi);
                } else if (!no_hc_pre_v2 && k_hc_down_w8a16_pre_v2_ != nullptr && hc.down_proj.N >= 128) {
                    l0_.launch(k_hc_down_w8a16_pre_v2_, (uint32_t)((hc.down_proj.N + 127) / 128), (uint32_t)((ms + 31) / 32), 1, 256, 1, 1,
                               d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                               d_hc_partial_inj_, d_hc_lr_, io_s,
                               ms, hc.down_proj.N, hc.down_proj.K, hi);
                } else {
                    l0_.launch(k_hc_down_w8a16_pre_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 128, 1, 1,
                               d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                               d_hc_partial_inj_, d_hc_lr_, io_s,
                               ms, hc.down_proj.N, hc.down_proj.K, hi);
                }
                static const bool no_hc_up_v2 = (std::getenv("XE_NO_HC_UP_V2") && std::atoi(std::getenv("XE_NO_HC_UP_V2")) != 0);
                if (!no_hc_up_v2 && !no_hc_pre_v2 && k_hc_up_w8a16_pre_v3_ != nullptr) {
                    l0_.launch(k_hc_up_w8a16_pre_v3_, (uint32_t)((H + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 256, 1, 1,
                               d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mo_s, ms, H, cfg_.hc_lowrank);
                } else if (!no_hc_up_v2 && k_hc_up_w8a16_pre_v2_ != nullptr) {
                    l0_.launch(k_hc_up_w8a16_pre_v2_, (uint32_t)((H + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 256, 1, 1,
                               d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mo_s, ms, H, cfg_.hc_lowrank);
                } else {
                    l0_.launch(k_hc_up_w8a16_pre_, (uint32_t)((H + 63) / 64), (uint32_t)((ms + 63) / 64), 1, 64, 1, 1,
                               d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                               d_hc_norm_, mo_s, ms, H, cfg_.hc_lowrank);
                }
            }
            return nullptr;
        }
        // Legacy W8A8 Prefill HC (XE_LEGACY_W8A8_HC=1)
        l0_.launch(k_hc_comb_norm_q8_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                   hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                   hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_,
                   d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        l0_.launch(k_hc_down_vnni_pre_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                   d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                   d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                   M, hc.down_proj.N, hc.down_proj.K, hi);
        l0_.launch(k_hc_lr_actq8_, (uint32_t)((M + 7) / 8), 1, 1, 128, 1, 1,
                   d_hc_lr_, d_hc_lr_i8_, d_hc_lr_sx_, M, cfg_.hc_lowrank);
        l0_.launch(k_hc_up_vnni_pre_, (uint32_t)((cfg_.hidden_size + 63) / 64), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                   d_hc_lr_i8_, d_hc_lr_sx_, hc.up_proj.q_pack, hc.up_proj.d_row,
                   d_hc_norm_, mixed_out, M, cfg_.hidden_size);
        return nullptr;
    }
    // H = 2048 keeps the one-uint4-per-thread kernel (bit-identical Qwen4-35B-A3B control); every other
    // width (Flash-Next H = 2560) uses the two-chunk-per-thread generic kernel.
    ze_kernel_handle_t k_hc_comb = (cfg_.hidden_size == 2048) ? k_hc_comb_norm_ : k_hc_comb_norm_gen_;
    if (k_hc_comb == nullptr) {
        throw std::runtime_error("Fail-closed: hidden_size != 2048 requires qwen4_hc_combine_grouped_rmsnorm_gen_bf16, missing from the loaded kernel pack");
    }
    l0_.launch(k_hc_comb, 4u, (uint32_t)M, 1, 256, 1, 1,
               hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
               hc.hc_norm, d_hc_norm_, cfg_.hidden_size, hp, cfg_.rms_norm_eps);
    launch_linear(hc.down_proj, d_hc_norm_, d_hc_lr_, M);
    l0_.launch(k_hc_silu_inj_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_hc_lr_, d_hc_norm_, hi ? hc.inject_w : d_dummy_, hi ? inj_out : d_dummy_,
               cfg_.hc_dim(), cfg_.hc_lowrank, hi);
    launch_linear(hc.up_proj, d_hc_lr_, d_hc_up_, M);
    l0_.launch(k_hc_up_mix_, (uint32_t)((cfg_.hidden_size + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_up_, d_hc_norm_, mixed_out, cfg_.hidden_size);
    return nullptr;
}

// WY prep + recurrence over token sub-ranges. prep writes ~36 KiB of WY factors per token that recur reads right
// back; over a whole 4096-token chunk that is ~144 MB per layer through DRAM, over 256 tokens it stays in L2.
// Bit-exact with one launch: prep is per 64-token chunk and recur carries its FP32 state through S_state.
// XE_WY_SUB sets the sub-range in tokens (rounded down to 64; below 64 = one launch).
void Qwen4Engine::launch_gdn_wy(void* S_state, int M, int Hk, int Hv, int commit_flag) {
    static const int sub_env = [] { const char* e = std::getenv("XE_WY_SUB"); return e ? std::atoi(e) : 256; }();
    // An uncommitted pass must leave S_state untouched, so it cannot be split.
    const int sub = (commit_flag && sub_env >= 64) ? (sub_env & ~63) : M;
    const size_t qkv_row = (size_t)2 * Hk * cfg_.gdn_k_head_dim + (size_t)Hv * cfg_.gdn_v_head_dim;
    const size_t k_row = (size_t)Hk * cfg_.gdn_k_head_dim;
    const size_t o_row = (size_t)Hv * cfg_.gdn_v_head_dim;
    const int write_out = 1;
    static const bool no_wy_recur_v2 = env_flag_on("XE_NO_GDN_WY_RECUR_V2");
    ze_kernel_handle_t k_recur = (!no_wy_recur_v2 && k_gdn_wy_recur_v2_ != nullptr)
                                 ? k_gdn_wy_recur_v2_ : k_gdn_wy_recur_;
    for (int t0 = 0; t0 < M; t0 += sub) {
        const int ms = std::min(sub, M - t0);
        const int n_chunks = (ms + 63) / 64;
        l0_.launch(k_gdn_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                   static_cast<uint16_t*>(d_qkv_conv_) + (size_t)t0 * qkv_row,
                   static_cast<float*>(d_gdn_qn_) + (size_t)t0 * k_row,
                   static_cast<float*>(d_gdn_kn_) + (size_t)t0 * k_row,
                   static_cast<float*>(d_gdn_dec_) + (size_t)t0 * Hv,
                   static_cast<float*>(d_gdn_bet_) + (size_t)t0 * Hv,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                   ms, Hk, Hv, n_chunks);
        l0_.launch(k_recur, 4u, (uint32_t)Hv, 1, 128, 1, 1,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                   S_state, static_cast<uint16_t*>(d_gdn_o_) + (size_t)t0 * o_row,
                   ms, Hv, n_chunks, commit_flag, write_out);
    }
}

void Qwen4Engine::launch_gdn_wy_l2_pipe(const Q4LayerWeights& lw, int M, int Hk, int Hv,
                                        int c_qkv, int in_stride, int z_off, int ab_stride,
                                        int commit_flag, void* out_buf, int row0) {
    auto* positions = static_cast<int*>(d_positions_) + row0;
    // Track A3 Win B: Pipeline conv1d -> prep_qkab -> wy_prep -> wy_recur -> norm_had_actq8 inside
    // sub-token slices sized to keep d_wy_* L2-hot (Hv <= 32 -> 512 tokens = 18 MiB; Hv = 48 -> 256 tokens
    // = 13.5 MiB instead of 27 MiB L2 thrash). XE_WY_SUB overrides cleanly.
    static const int sub_env = [] { const char* e = std::getenv("XE_WY_SUB"); return e ? std::atoi(e) : -1; }();
    const int sub_cfg = (sub_env >= 0) ? sub_env : ((Hv > 32) ? 256 : 512);
    const int sub = (commit_flag && sub_cfg >= 64) ? (sub_cfg & ~63) : M;
    const size_t o_row = (size_t)Hv * cfg_.gdn_v_head_dim;
    const int write_out = 1;

    const bool has_gdn_out_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::GDNOutProj)].active();
    const bool g_is_i8_had = q4_is_i8_tier(lw.gdn_out_proj) && lw.gdn_out_proj.had_block == 128;
    const int g_had_m_max = (g_is_i8_had && d_i8_x_rot_ != nullptr) ? max_batch_ : ((use_xmx_dense_ || g_is_i8_had) ? 16 : minv_m_max_);
    const bool fuse_out_i8_actq = (!has_gdn_out_lora &&
                                   M >= 1 && M <= g_had_m_max &&
                                   g_is_i8_had &&
                                   (Hv * cfg_.gdn_v_head_dim) == lw.gdn_out_proj.K &&
                                   !env_flag_on("XE_NO_D1B") &&
                                   i8_tier_uses_w8a8_pre(lw.gdn_out_proj, M) &&
                                   k_gdn_norm_had_actq8_ != nullptr);
    const bool fuse_out_w4_actq = (!has_gdn_out_lora && !fuse_out_i8_actq &&
                                   cfg_.gdn_v_head_dim == 128 &&
                                   (Hv * cfg_.gdn_v_head_dim) == lw.gdn_out_proj.K &&
                                   !env_flag_on("XE_NO_D1B") &&
                                   !env_flag_on("XE_NO_GDN_FUSED_W4_ACTQ") &&
                                   linear_writes_actq8_d_xi8(lw.gdn_out_proj, M, nullptr, false) &&
                                   k_gdn_norm_sig_fwht128_actq_ != nullptr);
    const bool fuse_out_actq8 = fuse_out_i8_actq || fuse_out_w4_actq;
    ze_kernel_handle_t k_gdn_out_actq = fuse_out_i8_actq ? k_gdn_norm_had_actq8_ : k_gdn_norm_sig_fwht128_actq_;
    void* gsigns = fuse_out_actq8 ? (lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K)) : nullptr;

    // Opt-in only: live B70 ablation showed the 3 bit-exact upgrades (WY recur v2 + MoE FGU v3 +
    // HC pre v2/v3) are both faster (+6.23% @ 4K, +2.05% @ 32K, +1.64% @ 128K) and ndiff=0,
    // whereas strided L2-norm inside conv_wy_prep_c64 adds minor rounding drift and slightly lower tok/s.
    static const bool enable_gdn_conv_wy_fuse = env_flag_on("XE_GDN_CONV_WY_FUSE") && !env_flag_on("XE_NO_GDN_CONV_WY_FUSE");
    static const bool no_wy_recur_v2          = env_flag_on("XE_NO_GDN_WY_RECUR_V2");
    const bool use_conv_wy_fuse = (enable_gdn_conv_wy_fuse && k_gdn_conv_wy_prep_ != nullptr &&
                                   cfg_.gdn_k_head_dim == 128 && cfg_.gdn_v_head_dim == 128 &&
                                   Hk > 0 && Hv > 0 && (Hv % Hk) == 0 &&
                                   (in_stride & 31) == 0 && (c_qkv & 31) == 0);
    ze_kernel_handle_t k_recur = (!no_wy_recur_v2 && k_gdn_wy_recur_v2_ != nullptr)
                                 ? k_gdn_wy_recur_v2_ : k_gdn_wy_recur_;

    for (int t0 = 0; t0 < M; t0 += sub) {
        const int ms = std::min(sub, M - t0);
        const int n_chunks = (ms + 63) / 64;
        if (use_conv_wy_fuse) {
            l0_.launch(k_gdn_conv_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                       d_qkvz_, lw.conv1d_w, lw.conv_ring, positions,
                       static_cast<uint16_t*>(d_ab_) + (size_t)t0 * ab_stride,
                       lw.A_log, lw.dt_bias,
                       d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                       ms, Hk, Hv, n_chunks, in_stride, ab_stride, t0);
        } else {
            l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv + 2047) / 2048), (uint32_t)((ms + 15) / 16), 1, 256, 1, 1,
                       d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, positions,
                       ms, c_qkv, in_stride, t0);
            l0_.launch(k_gdn_prep_qkab_, (uint32_t)((ms + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                       d_qkv_conv_, static_cast<uint16_t*>(d_ab_) + (size_t)t0 * ab_stride,
                       lw.A_log, lw.dt_bias,
                       d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, ms, Hk, Hv, ab_stride);
            l0_.launch(k_gdn_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                       d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_,
                       d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                       ms, Hk, Hv, n_chunks);
        }
        void* o_dst = fuse_out_actq8
            ? d_gdn_o_
            : static_cast<void*>(static_cast<uint16_t*>(d_gdn_o_) + (size_t)t0 * o_row);
        l0_.launch(k_recur, 4u, (uint32_t)Hv, 1, 128, 1, 1,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                   lw.S_state, o_dst, ms, Hv, n_chunks, commit_flag, write_out);
        if (fuse_out_actq8) {
            l0_.launch(k_gdn_out_actq, (uint32_t)ms, 1, 1, 256, 1, 1,
                       d_gdn_o_, static_cast<uint16_t*>(d_qkvz_) + (size_t)t0 * in_stride,
                       lw.gdn_norm_w, gsigns,
                       static_cast<int8_t*>(d_xi8_) + (size_t)t0 * o_row,
                       static_cast<float*>(d_sx_) + t0,
                       z_off, in_stride, Hv, ms, cfg_.rms_norm_eps);
        }
    }
    if (commit_flag) {
        l0_.launch(k_gdn_conv_commit_, (uint32_t)((c_qkv + 255) / 256), 3u, 1, 256, 1, 1,
                   d_qkvz_, lw.conv_ring, positions, M, c_qkv, in_stride);
    }
    if (fuse_out_actq8) {
        launch_linear(lw.gdn_out_proj, d_gdn_y_, out_buf, M, fuse_out_i8_actq ? d_xi8_ : nullptr, false, d_xi8_, d_sx_);
    } else {
        launch_gdn_output(lw, M, z_off, in_stride, Hv, true, out_buf);
    }
}

void Qwen4Engine::launch_lora_apply(const Q4LoraDevProj& proj, const void* x, void* dst, int M,
                                    int dst_stride, int col_offset, float scale) {
    if (!proj.active()) return;
    if (proj.a == nullptr || proj.b == nullptr || proj.rank < 1 || proj.rank > 64 || proj.in_dim <= 0 || proj.out_dim <= 0 ||
        col_offset < 0 || col_offset + proj.out_dim > dst_stride) {
        throw std::runtime_error("Fail-closed: corrupt runtime LoRA projection metadata");
    }
    if (d_lora_h_ == nullptr) {
        throw std::runtime_error("Fail-closed: LoRA hidden scratch is not allocated but a layer carries LoRA weights");
    }
    l0_.launch(k_lora_a_proj_, (uint32_t)proj.rank, (uint32_t)M, 1, 16, 1, 1,
               x, proj.a, d_lora_h_, M, proj.in_dim, proj.rank);
    l0_.launch(k_lora_b_add_, (uint32_t)((proj.out_dim + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               dst, proj.b, d_lora_h_, M, dst_stride, col_offset, proj.out_dim, proj.rank, scale);
}

void Qwen4Engine::launch_lora_qkv(const Q4LayerWeights& lw, const void* x, int M) {
    const auto& q = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::QProj)];
    const auto& k = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::KProj)];
    const auto& v = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::VProj)];
    if (!q.active() && !k.active() && !v.active()) return;
    const int Hq = lw.attn_o_proj.K / cfg_.head_dim;
    const int Hkv = (lw.qkv_gate_proj.N - Hq * 2 * cfg_.head_dim) / (2 * cfg_.head_dim);
    const int D = cfg_.head_dim;
    const int stride = lw.qkv_gate_proj.N;
    const int q_cols = Hq * 2 * D;   // fused q + sigmoid gate columns [0, q_cols), then k, then v
    launch_lora_apply(q, x, d_qkv_gate_, M, stride, 0, lw.lora_scale);
    launch_lora_apply(k, x, d_qkv_gate_, M, stride, q_cols, lw.lora_scale);
    launch_lora_apply(v, x, d_qkv_gate_, M, stride, q_cols + Hkv * D, lw.lora_scale);
}

void Qwen4Engine::launch_lora_gdn_in(const Q4LayerWeights& lw, const void* x, int M) {
    const auto& qkv = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::InProjQKV)];
    const auto& z = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::InProjZ)];
    if (!qkv.active() && !z.active()) return;
    const int stride = lw.in_proj_qkvz.N;      // contiguous q, k, v, then z columns
    const int qkv_cols = cfg_.gdn_qkv_dim();
    launch_lora_apply(qkv, x, d_qkvz_, M, stride, 0, lw.lora_scale);
    launch_lora_apply(z, x, d_qkvz_, M, stride, qkv_cols, lw.lora_scale);
}

void Qwen4Engine::launch_lora_attn_out(const Q4LayerWeights& lw, void* out, int M) {
    const auto& o = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::OProj)];
    launch_lora_apply(o, d_attn_out_, out, M, cfg_.hidden_size, 0, lw.lora_scale);
}

void Qwen4Engine::launch_lora_gdn_out(const Q4LayerWeights& lw, void* out, int M) {
    const auto& o = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::GDNOutProj)];
    launch_lora_apply(o, d_gdn_y_, out, M, cfg_.hidden_size, 0, lw.lora_scale);
}

void Qwen4Engine::launch_lora_shared_gu(const Q4LayerWeights& lw, const void* x, int M) {
    const auto& g = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedGateProj)];
    const auto& u = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedUpProj)];
    if (!g.active() && !u.active()) return;
    const int I = lw.sh_down.K;
    const int stride = lw.sh_gate_up.N;       // contiguous gate columns [0, I), then up columns [I, 2I)
    launch_lora_apply(g, x, d_sh_gu_, M, stride, 0, lw.lora_scale);
    launch_lora_apply(u, x, d_sh_gu_, M, stride, I, lw.lora_scale);
}

void Qwen4Engine::launch_lora_shared_down(const Q4LayerWeights& lw, void* dst, int M) {
    const auto& d = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedDownProj)];
    launch_lora_apply(d, d_sh_act_, dst, M, cfg_.hidden_size, 0, lw.lora_scale);
}

void Qwen4Engine::launch_qsa_topk512(void* scores, void* positions, void* sel, int rows, int score_stride) {
    const int hist_groups = qwen4_qsa_topk_hist_groups(rows, score_stride);
    if (hist_groups > 0) {
        l0_.launch(k_idx_topk_hist_, (uint32_t)hist_groups, (uint32_t)rows, 1, 256, 1, 1,
                   scores, positions, d_idx_topk_hist_, score_stride);
        l0_.launch(k_idx_topk_collect_, (uint32_t)hist_groups, (uint32_t)rows, 1, 256, 1, 1,
                   scores, positions, d_idx_topk_hist_, d_idx_topk_cand_, d_idx_topk_cnt_, score_stride);
    }
    l0_.launch(k_idx_topk512_, (uint32_t)rows, 1, 1, 256, 1, 1,
               scores, positions, d_idx_topk_hist_, d_idx_topk_cand_, d_idx_topk_cnt_, sel, score_stride, hist_groups);
}

void Qwen4Engine::launch_qsa(const Q4LayerWeights& lw, void* x, void* out, int M, int bucket, void* x_prerot,
                             const Q4QsaChunkShape& chunk, bool exact_m1, int row0) {
    auto* positions = static_cast<int*>(d_positions_) + row0;
    const int num_splits = bucket_splits(bucket);
    const bool use_sparse = (bucket >= 2);
    const int H = cfg_.hidden_size;
    const int Hq = lw.attn_o_proj.K / cfg_.head_dim;
    const int Hkv = (lw.qkv_gate_proj.N - Hq * 2 * cfg_.head_dim) / (2 * cfg_.head_dim);
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    // The XMX prefill and the sparse decode kernels carry 8 GQA heads per launch (16 / 8 sub-groups); Hq/Hkv > 8 (Flash-Next: 12)
    // takes ceil(gqa / 8) passes, each with its own head_base. gqa <= 8 is one pass (head_base 0), unchanged.
    if (gqa < 1 || gqa > 16 || Hq != gqa * Hkv) {
        throw std::runtime_error("Fail-closed: QSA needs Hq = gqa * Hkv with 1 <= gqa <= 16 (Hq " + std::to_string(Hq) + ", Hkv " + std::to_string(Hkv) + ")");
    }
    const float scale = 1.0f / std::sqrt((float)D);
    // K = INT8 / V = Manifold4b decode and verify rows (M <= step_decode_rows_), plus XE_K8V4_XMX_PREFILL=0 fallback,
    // run the decode kernel (dense rows) or sparse stage 1 (indexer-selected rows) in row chunks that fit d_mid_o_.
    // A row's arithmetic depends on neither M nor the chunk, so verify rows match serial decode bit for bit.
    // Prompt prefill chunks (M > step_decode_rows_) run the native XMX prefill kernel unless opted out.
    const bool asym_xmx_pre = kv_asym() && q4_k8v4_use_xmx_prefill(k8v4_xmx_prefill_, M, step_decode_rows_);
    auto asym_rows_per_launch = [&](int splits) {
        return std::max(1, (int)(mid_slots_ / ((size_t)Hq * (size_t)splits)));
    };
    auto launch_qsa_asym_dense = [&](int r0, int rows, int splits) {
        const int cap = asym_rows_per_launch(splits);
        for (int c0 = r0; c0 < r0 + rows; c0 += cap) {
            const int n = std::min(cap, r0 + rows - c0);
            void* q_c   = static_cast<uint16_t*>(d_q_) + (size_t)c0 * Hq * D;
            void* out_c = static_cast<uint16_t*>(d_attn_out_) + (size_t)c0 * Hq * D;
            l0_.launch(k_attn_dec_s1_asym_, (uint32_t)splits, (uint32_t)Hkv, (uint32_t)n, (uint32_t)(gqa * 16), 1, 1,
                       q_c, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink, positions + c0,
                       d_mid_o_, d_mid_ml_, out_c, Hq, Hkv, D, splits, 0, 0, scale);
            if (splits > 1) {
                l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)n, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, out_c, Hq, D, splits);
            }
        }
    };
    auto launch_qsa_asym_sparse = [&](int r0, int rows, int splits) {
        const int cap = asym_rows_per_launch(splits);
        for (int c0 = r0; c0 < r0 + rows; c0 += cap) {
            const int n = std::min(cap, r0 + rows - c0);
            void* q_c   = static_cast<uint16_t*>(d_q_) + (size_t)c0 * Hq * D;
            void* sel_c = static_cast<int*>(d_idx_sel_) + (size_t)c0 * cfg_.idx_sel_groups();
            void* out_c = static_cast<uint16_t*>(d_attn_out_) + (size_t)c0 * Hq * D;
            for (int hb = 0; hb < gqa; hb += 8) {
                l0_.launch(k_qsa_sparse_s1_asym_, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)n, 128, 1, 1,
                           q_c, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink, sel_c, positions + c0,
                           d_mid_o_, d_mid_ml_, Hq, Hkv, splits, scale, hb);
            }
            l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)n, 1, 256, 1, 1,
                       d_mid_o_, d_mid_ml_, out_c, Hq, D, splits);
        }
    };
    // gqa = 12 k8v4 XMX prefill in one launch: 24 subgroups stage each K/V tile once for all 12 heads instead of once
    // per 8-head pass. Every (head, D-half) subgroup runs the two-pass arithmetic, so the output bits are the same.
    const bool asym_g12 = kv_asym() && gqa == 12 && k_qsa_xmx_pre_v2_asym_g12_ != nullptr;
    auto launch_asym_xmx_g12 = [&](uint32_t tiles, void* q, int* pos, void* o, int rows, int sparse) {
        l0_.launch(k_qsa_xmx_pre_v2_asym_g12_, tiles, (uint32_t)Hkv, 1, 384, 1, 1,
                   q, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink,
                   d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_, pos, o, rows, Hq, Hkv, scale, sparse);
    };

    // 1. QKV+Gate projection + (1+w) QK-norm + partial RoPE + KV store
    launch_linear(lw.qkv_gate_proj, x, d_qkv_gate_, M, x_prerot, exact_m1);
    launch_lora_qkv(lw, x, M);
    if (mrope_step_active_) {
        if (kv_asym()) {
            throw std::runtime_error("Fail-closed: KV layout " + q4_kv_layout_name(kv_layout_) +
                                     " has no mRoPE KV store kernel (image prompts)");
        } else if (kv_is_manifold()) {
            l0_.launch(k_qkv_gate_mrope_mf_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 16, 1, 1,
                       d_qkv_gate_, positions, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink, Hq, Hkv, cfg_.rms_norm_eps);
        } else if (kv_sym(Q4KvQuant::Int4)) {
            l0_.launch(k_qkv_gate_mrope_i4_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, positions, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, Hq, Hkv, cfg_.rms_norm_eps);
        } else if (kv_sym(Q4KvQuant::Int8)) {
            l0_.launch(k_qkv_gate_mrope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, positions, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, Hq, Hkv, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_qkv_gate_mrope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, positions, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
        }
    } else {
        if (kv_asym()) {
            l0_.launch(k_qkv_gate_rope_asym_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 16, 1, 1,
                       d_qkv_gate_, positions, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink, Hq, Hkv, cfg_.rms_norm_eps);
        } else if (kv_is_manifold()) {
            l0_.launch(k_qkv_gate_rope_mf_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 16, 1, 1,
                       d_qkv_gate_, positions, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink, Hq, Hkv, cfg_.rms_norm_eps);
        } else if (kv_sym(Q4KvQuant::Int4)) {
            l0_.launch(k_qkv_gate_rope_i4_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, positions, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, Hq, Hkv, cfg_.rms_norm_eps);
        } else if (kv_sym(Q4KvQuant::Int8)) {
            l0_.launch(k_qkv_gate_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, positions, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, Hq, Hkv, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_qkv_gate_rope_, (uint32_t)(M >= 16 ? (Hq + Hkv + 7) / 8 : Hq + Hkv), (uint32_t)M, 1, M >= 16 ? 128 : 16, 1, 1,
                       d_qkv_gate_, positions, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
        }
    }

    // 2. Always maintain QSA Indexer compressed keys (even when pos < 2051!)
    // Pool first: k_idx_pool_ reads prior-chunk boundary keys from idx_raw_k_ring before k_idx_qk_prep_ overwrites it.
    launch_bf16_linear(x, lw.idx_qk_w, d_idx_qk_, M, cfg_.idx_qk_dim(), H);
    uint32_t pool_wgs = (uint32_t)((M + 3) / 4);
    const uint32_t idx_heads = (uint32_t)(cfg_.indexer_n_heads + cfg_.indexer_kv_heads);
    if (mrope_step_active_) {
        const auto [t, h, w] = mrope_pool_prev_;
        l0_.launch(k_idx_pool_mrope_, pool_wgs, 1, 1, 64, 1, 1,
                   d_idx_qk_, lw.idx_raw_k_ring, d_inv_freq_, lw.idx_k_ln, lw.idx_k_pool,
                   positions, M, cfg_.rms_norm_eps, d_mrope_pos_, t, h, w);
        l0_.launch(k_idx_qk_mrope_, idx_heads, (uint32_t)M, 1, 64, 1, 1,
                   d_idx_qk_, positions, d_inv_freq_, lw.idx_q_ln, d_idx_q_, lw.idx_raw_k_ring,
                   M, cfg_.rms_norm_eps, d_mrope_pos_);
    } else if (M <= 60 && k_idx_qk_pool_ != nullptr) {
        l0_.launch(k_idx_qk_pool_, idx_heads, (uint32_t)M, 1, 64, 1, 1,
                   d_idx_qk_, d_inv_freq_, lw.idx_q_ln, lw.idx_k_ln,
                   d_idx_q_, lw.idx_raw_k_ring, lw.idx_k_pool, positions, M, cfg_.rms_norm_eps);
    } else {
        l0_.launch(k_idx_pool_, pool_wgs, 1, 1, 64, 1, 1,
                   d_idx_qk_, lw.idx_raw_k_ring, d_inv_freq_, lw.idx_k_ln, lw.idx_k_pool,
                   positions, M, cfg_.rms_norm_eps);
        l0_.launch(k_idx_qk_prep_, idx_heads, (uint32_t)M, 1, 64, 1, 1,
                   d_idx_qk_, positions, d_inv_freq_, lw.idx_q_ln, d_idx_q_, lw.idx_raw_k_ring,
                   M, cfg_.rms_norm_eps);
    }

    // 3. Attention: keep the chunk at its original size while switching attention modes at the
    // exact dense/sparse boundary. The first dense rows never need index scores or a tile union.
    const int m_dense = chunk.m_dense;
    const int sparse_q_off = m_dense;
    const int sparse_m = M - sparse_q_off;
    if (m_dense > 0 && kv_asym() && !asym_xmx_pre) {
        launch_qsa_asym_dense(0, m_dense, num_splits);
    } else if (m_dense > 0) {
        const uint32_t dense_tiles = (uint32_t)((m_dense + 7) / 8);
        if (asym_g12) launch_asym_xmx_g12(dense_tiles, d_q_, positions, d_attn_out_, m_dense, 0);
        for (int hb = 0; hb < gqa && !asym_g12; hb += 8) {
            if (kv_asym()) {
                l0_.launch(k_qsa_xmx_pre_v2_asym_, dense_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink,
                           d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                           positions, d_attn_out_, m_dense, Hq, Hkv, scale, 0, hb);
            } else if (kv_is_manifold()) {
                l0_.launch(k_qsa_xmx_pre_v2_mf_, dense_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink,
                           d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                           positions, d_attn_out_, m_dense, Hq, Hkv, scale, 0, hb);
            } else if (kv_sym(Q4KvQuant::Int4)) {
                l0_.launch(k_qsa_xmx_pre_v2_i4_, dense_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                           d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                           positions, d_attn_out_, m_dense, Hq, Hkv, scale, 0, hb);
            } else if (kv_sym(Q4KvQuant::Int8)) {
                l0_.launch(k_qsa_xmx_pre_v2_i8_, dense_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                           d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                           positions, d_attn_out_, m_dense, Hq, Hkv, scale, 0, hb);
            } else {
                l0_.launch(k_qsa_xmx_pre_v2_, dense_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                           positions, d_attn_out_, m_dense, Hq, Hkv, scale, 0, hb);
            }
        }
    }
    if (!use_sparse && m_dense == 0) {
        if (kv_asym() && !asym_xmx_pre) {
            launch_qsa_asym_dense(0, M, num_splits);
        } else if (M > step_decode_rows_) {
            int sp0 = 0;
            if (asym_g12) launch_asym_xmx_g12((uint32_t)((M + 7) / 8), d_q_, positions, d_attn_out_, M, sp0);
            for (int hb = 0; hb < gqa && !asym_g12; hb += 8) {
                if (kv_asym()) {
                    l0_.launch(k_qsa_xmx_pre_v2_asym_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions, d_attn_out_, M, Hq, Hkv, scale, sp0, hb);
                } else if (kv_is_manifold()) {
                    l0_.launch(k_qsa_xmx_pre_v2_mf_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions, d_attn_out_, M, Hq, Hkv, scale, sp0, hb);
                } else if (kv_sym(Q4KvQuant::Int4)) {
                    l0_.launch(k_qsa_xmx_pre_v2_i4_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions, d_attn_out_, M, Hq, Hkv, scale, sp0, hb);
                } else if (kv_sym(Q4KvQuant::Int8)) {
                    l0_.launch(k_qsa_xmx_pre_v2_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions, d_attn_out_, M, Hq, Hkv, scale, sp0, hb);
                } else {
                    l0_.launch(k_qsa_xmx_pre_v2_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions, d_attn_out_, M, Hq, Hkv, scale, sp0, hb);
                }
            }
        } else {
            if (kv_is_manifold()) {
                l0_.launch(k_attn_dec_s1_mf_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink, positions,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, scale);
            } else if (kv_sym(Q4KvQuant::Int4)) {
                l0_.launch(k_attn_dec_s1_i4_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, positions,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, scale);
            } else if (kv_sym(Q4KvQuant::Int8)) {
                l0_.launch(k_attn_dec_s1_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, positions,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, scale);
            } else if (attn_xmx_ && num_splits > 1 && q4_xmx_attn_gqa_supported(gqa, D)) {
                l0_.launch(k_attn_dec_s1_xmx_, (uint32_t)num_splits, q4_xmx_attn_grid_y(Hkv, gqa), (uint32_t)M,
                           256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, positions,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, scale);
            } else {
                l0_.launch(k_attn_dec_s1_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, positions,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, scale);
            }
            if (num_splits > 1) {
                l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
            }
        }
    } else {
        const int score_stride = chunk.score_stride > 0 ? chunk.score_stride : bucket_score_stride(bucket);
        const int q_end = sparse_q_off + sparse_m;
        // Keep [q_tile, score_stride] FP32 inside B70's 24 MiB L2 (<= 12 MiB) so topk512 hits L2. At an 8K context a
        // prefill launch covers 1536 rows (was 128): 12x fewer launches, each row computed exactly as before.
        const int q_tile = qwen4_idx_q_tile(M, M > step_decode_rows_, score_stride);
        for (int q0 = sparse_q_off; q0 < q_end; q0 += q_tile) {
            int qm = std::min(q_tile, q_end - q0);
            void* iq_tile  = static_cast<uint16_t*>(d_idx_q_) + (size_t)q0 * cfg_.idx_q_dim();
            void* pos_tile = positions + q0;
            void* sel_tile = static_cast<int*>(d_idx_sel_) + (size_t)q0 * cfg_.idx_sel_groups();
            if (M > step_decode_rows_ && k_idx_score_xmx_nb4_ != nullptr) {
                // Prefill: each subgroup reuses one Q load for 32 groups (4x fewer Q reads per score), same score bits.
                l0_.launch(k_idx_score_xmx_nb4_, (uint32_t)((score_stride + 255) / 256), (uint32_t)((qm + 15) / 16), 1, 128, 1, 1,
                           iq_tile, lw.idx_k_pool, pos_tile, d_idx_scores_, qm, score_stride);
            } else if (M > step_decode_rows_ || score_stride >= 1024) {
                l0_.launch(k_idx_score_xmx_, (uint32_t)((score_stride + 63) / 64), (uint32_t)((qm + 15) / 16), 1, 128, 1, 1,
                           iq_tile, lw.idx_k_pool, pos_tile, d_idx_scores_, qm, score_stride);
            } else {
                l0_.launch(k_idx_score_, (uint32_t)((score_stride + 15) / 16), (uint32_t)qm, 1, 256, 1, 1,
                           iq_tile, lw.idx_k_pool, pos_tile, d_idx_scores_, score_stride);
            }
            launch_qsa_topk512(d_idx_scores_, pos_tile, sel_tile, qm, score_stride);
        }
        if (kv_asym() && !asym_xmx_pre) {
            launch_qsa_asym_sparse(sparse_q_off, sparse_m, std::min(num_splits, 64));
        } else if (M > step_decode_rows_) {
            uint32_t n_tiles = (uint32_t)((sparse_m + 7) / 8);
            auto* idx_sel_sparse = static_cast<int*>(d_idx_sel_) + (size_t)sparse_q_off * cfg_.idx_sel_groups();
            auto* positions_sparse = positions + sparse_q_off;
            auto* q_sparse = static_cast<uint16_t*>(d_q_) + (size_t)sparse_q_off * Hq * D;
            auto* attn_sparse = static_cast<uint16_t*>(d_attn_out_) + (size_t)sparse_q_off * Hq * D;
            l0_.launch(k_qsa_tile8_union_, n_tiles, 1, 1, 256, 1, 1,
                       idx_sel_sparse, positions_sparse, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_, sparse_m);
            int sp1 = 1;
            if (asym_g12) launch_asym_xmx_g12(n_tiles, q_sparse, positions_sparse, attn_sparse, sparse_m, sp1);
            for (int hb = 0; hb < gqa && !asym_g12; hb += 8) {
                if (kv_asym()) {
                    l0_.launch(k_qsa_xmx_pre_v2_asym_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                               q_sparse, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.v_sink,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions_sparse, attn_sparse, sparse_m, Hq, Hkv, scale, sp1, hb);
                } else if (kv_is_manifold()) {
                    l0_.launch(k_qsa_xmx_pre_v2_mf_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                               q_sparse, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions_sparse, attn_sparse, sparse_m, Hq, Hkv, scale, sp1, hb);
                } else if (kv_sym(Q4KvQuant::Int4)) {
                    l0_.launch(k_qsa_xmx_pre_v2_i4_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                               q_sparse, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions_sparse, attn_sparse, sparse_m, Hq, Hkv, scale, sp1, hb);
                } else if (kv_sym(Q4KvQuant::Int8)) {
                    l0_.launch(k_qsa_xmx_pre_v2_i8_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                               q_sparse, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                               d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions_sparse, attn_sparse, sparse_m, Hq, Hkv, scale, sp1, hb);
                } else {
                    l0_.launch(k_qsa_xmx_pre_v2_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                               q_sparse, lw.k_cache, lw.v_cache, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                               positions_sparse, attn_sparse, sparse_m, Hq, Hkv, scale, sp1, hb);
                }
            }
        } else {
            int sp_splits = std::min(num_splits, 64);
            for (int hb = 0; hb < gqa; hb += 8) {
                if (kv_is_manifold()) {
                    l0_.launch(k_qsa_sparse_s1_mf_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, lw.k_sink, lw.v_sink, d_idx_sel_, positions,
                               d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                } else if (kv_sym(Q4KvQuant::Int4)) {
                    l0_.launch(k_qsa_sparse_s1_i4_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_idx_sel_, positions,
                               d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                } else if (kv_sym(Q4KvQuant::Int8)) {
                    l0_.launch(k_qsa_sparse_s1_i8_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_idx_sel_, positions,
                               d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                } else {
                    l0_.launch(k_qsa_sparse_s1_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_idx_sel_, positions,
                               d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                }
            }
            l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, sp_splits);
        }
    }

    launch_qsa_output(lw, out, M, Hq * D, true, exact_m1);
}

void Qwen4Engine::launch_qsa_output(const Q4LayerWeights& lw, void* out, int M, int width, bool fuse_had, bool exact_m1) {
    // 4. Output sigmoid gate + o_proj (Wave 4 D1-b + Track A3 fused had128+actq8)
    const bool has_o_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::OProj)].active();
    if (has_o_lora) fuse_had = false;  // materialize the exact un-rotated gated activation for the LoRA input
    const bool o_is_i8_had = q4_is_i8_tier(lw.attn_o_proj) && lw.attn_o_proj.had_block == 128;
    const int dense_rot_cap = std::max(max_decode_batch_, 16);
    const int o_had_m_max = (o_is_i8_had && d_i8_x_rot_ != nullptr) ? max_batch_ : ((use_xmx_dense_ || o_is_i8_had) ? 16 : minv_m_max_);
    if (fuse_had && M >= 1 && M <= o_had_m_max && (o_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.attn_o_proj.bits == 4)) &&
        (width & 127) == 0 && width == lw.attn_o_proj.K && !env_flag_on("XE_NO_D1B")) {
        void* osigns = lw.attn_o_proj.signs ? lw.attn_o_proj.signs : signs_by_k_.at(lw.attn_o_proj.K);
        if (i8_tier_uses_w8a8_pre(lw.attn_o_proj, M) && k_attn_gate_had_actq8_ != nullptr) {
            l0_.launch(k_attn_gate_had_actq8_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_attn_out_, d_gate_, osigns, d_xi8_, d_sx_, width);
            launch_linear(lw.attn_o_proj, d_attn_out_, out, M, d_xi8_, exact_m1);
        } else {
            void* orot_dst = (M <= dense_rot_cap) ? d_dense_x_rot_ : d_i8_x_rot_;
            l0_.launch(k_attn_gate_had_, (uint32_t)(width / 128), (uint32_t)M, 1, 16, 1, 1,
                       d_attn_out_, d_gate_, osigns, orot_dst, width);
            launch_linear(lw.attn_o_proj, d_attn_out_, out, M, orot_dst, exact_m1);
        }
    } else {
        l0_.launch(k_attn_gate_mul_, (uint32_t)((width + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_attn_out_, d_gate_, width);
        launch_linear(lw.attn_o_proj, d_attn_out_, out, M, nullptr, exact_m1);
    }
    launch_lora_attn_out(lw, out, M);
}

void Qwen4Engine::launch_gdn_output(const Q4LayerWeights& lw, int M, int z_off, int in_stride, int Hv, bool fuse_had, void* out_buf, bool exact_m1) {
    void* dst = out_buf ? out_buf : d_blk_out_;
    const bool has_out_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::GDNOutProj)].active();
    if (has_out_lora) fuse_had = false;  // materialize the exact un-rotated post-norm/post-gate activation
    const bool g_is_i8_had = q4_is_i8_tier(lw.gdn_out_proj) && lw.gdn_out_proj.had_block == 128;
    const int dense_rot_cap = std::max(max_decode_batch_, 16);
    const int g_had_m_max = (g_is_i8_had && d_i8_x_rot_ != nullptr) ? max_batch_ : ((use_xmx_dense_ || g_is_i8_had) ? 16 : minv_m_max_);
    if (fuse_had && M >= 1 && M <= g_had_m_max && (g_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.gdn_out_proj.bits == 4)) &&
        (Hv * cfg_.gdn_v_head_dim) == lw.gdn_out_proj.K && !env_flag_on("XE_NO_D1B")) {
        void* gsigns = lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K);
        if (i8_tier_uses_w8a8_pre(lw.gdn_out_proj, M) && k_gdn_norm_had_actq8_ != nullptr) {
            l0_.launch(k_gdn_norm_had_actq8_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_gdn_o_, d_qkvz_, lw.gdn_norm_w, gsigns, d_xi8_, d_sx_, z_off, in_stride, Hv, M, cfg_.rms_norm_eps);
            launch_linear(lw.gdn_out_proj, d_gdn_y_, dst, M, d_xi8_, exact_m1);
        } else {
            void* grot_dst = (M <= dense_rot_cap) ? d_dense_x_rot_ : d_i8_x_rot_;
            l0_.launch(k_gdn_norm_had_, (uint32_t)Hv, (uint32_t)((M + 7) / 8), 1, 128, 1, 1,
                       d_gdn_o_, d_qkvz_, lw.gdn_norm_w, gsigns, grot_dst, z_off, in_stride, Hv, M, cfg_.rms_norm_eps);
            launch_linear(lw.gdn_out_proj, d_gdn_y_, dst, M, grot_dst, exact_m1);
        }
    } else if (fuse_had && !has_out_lora && cfg_.gdn_v_head_dim == 128 &&
               (Hv * cfg_.gdn_v_head_dim) == lw.gdn_out_proj.K &&
               !env_flag_on("XE_NO_D1B") && !env_flag_on("XE_NO_GDN_FUSED_W4_ACTQ") &&
               linear_writes_actq8_d_xi8(lw.gdn_out_proj, M, nullptr, exact_m1) &&
               k_gdn_norm_sig_fwht128_actq_ != nullptr) {
        void* gsigns = lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K);
        l0_.launch(k_gdn_norm_sig_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_gdn_o_, d_qkvz_, lw.gdn_norm_w, gsigns, d_xi8_, d_sx_, z_off, in_stride, Hv, M, cfg_.rms_norm_eps);
        launch_linear(lw.gdn_out_proj, d_gdn_y_, dst, M, nullptr, exact_m1, d_xi8_, d_sx_);
    } else {
        l0_.launch(k_gdn_norm_sig_, (uint32_t)((Hv + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                   d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, z_off, in_stride, Hv, cfg_.rms_norm_eps);
        launch_linear(lw.gdn_out_proj, d_gdn_y_, dst, M, nullptr, exact_m1);
    }
    launch_lora_gdn_out(lw, dst, M);
}

// num_experts == 0: gate_up -> SiLU-gated -> down. x_prerot rotation is never requested for a dense MLP
// (mlp_hc_rot_signs needs expert weights), so x is the plain mixed state.
void Qwen4Engine::launch_dense_mlp(const Q4LayerWeights& lw, void* x, void* out, int M, bool exact_m1) {
    const int I = lw.sh_down.K;
    launch_linear(lw.sh_gate_up, x, d_sh_gu_, M, nullptr, exact_m1);
    launch_lora_shared_gu(lw, x, M);
    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1, d_sh_gu_, d_sh_act_, I);
    launch_linear(lw.sh_down, d_sh_act_, out, M, nullptr, exact_m1);
    launch_lora_shared_down(lw, out, M);
}

void Qwen4Engine::launch_moe_bucket(int P, int tile_sz, bool inv_perm) {
    const int E = cfg_.num_experts;
    const int B = E + 1;
    if (B <= 513) {  // hist[513] / sgb[16][513] in SLM: E <= 512
        const uint32_t nb = (uint32_t)((P + kMoeBucketChunk - 1) / kMoeBucketChunk);
        void* inv = inv_perm ? d_moe_inv_perm_ : nullptr;
        l0_.launch(k_moe_bucket_hist_, nb, 1u, 1u, 256u, 1u, 1u, d_topk_ids_, d_moe_counts_, E, P);
        l0_.launch(k_moe_bucket_scatter_, nb, 1u, 1u, 256u, 1u, 1u,
                   d_topk_ids_, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, d_moe_perm_, inv, E, P, tile_sz);
        return;
    }
    if (inv_perm) throw std::runtime_error("Fail-closed: MoE InvPerm bucketing needs num_experts + 1 <= 513");
    l0_.launch(k_moe_bzero_,    (uint32_t)((B + 15) / 16), 1, 1, 16, 1, 1, d_moe_counts_, B);
    l0_.launch(k_moe_bcount_,   (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, E, P);
    l0_.launch(k_moe_bscan32_,  1, 1, 1, 256, 1, 1, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, B, tile_sz);
    l0_.launch(k_moe_bscatter_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, d_moe_perm_, E, P);
}

void Qwen4Engine::launch_moe_w3a8_fused_gu(
    int I_exp, uint32_t max_tiles,
    void* xi8, void* sx, const Q4MoE& eg, void* ed_signs,
    void* tiles, void* ntiles, void* out_xi8, void* out_sx, int P) {
    if (I_exp == 640) {
        l0_.launch(k_moe_w3a8_gu_silu_i640_, max_tiles * 2u, 1u, 1u, 320u, 1u, 1u,
                   xi8, sx, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   ed_signs, tiles, ntiles, out_xi8, out_sx, P, eg.K, eg.E);
    } else if (I_exp == 512) {
        l0_.launch(k_moe_w3a8_gu_silu_i512_, max_tiles * 2u, 1u, 1u, 512u, 1u, 1u,
                   xi8, sx, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   ed_signs, tiles, ntiles, out_xi8, out_sx, P, eg.K, eg.E);
    } else {
        throw std::runtime_error("Fail-closed: fused W3A8 MoE gate_up supports only I in {512, 640}, got " + std::to_string(I_exp));
    }
}

void Qwen4Engine::launch_moe(const Q4LayerWeights& lw, void* x, void* out, int M, bool x_rot_ready, bool exact_m1, int expert_row_base) {
    if (cfg_.num_experts == 0) {
        launch_dense_mlp(lw, x, out, M, exact_m1);
        return;
    }
    if (exact_m1 && M > kMaxSingleVerifyM) {
        // Wider than one exact pass: <= 16-row slices, each on the exact path of its width. A rotation the HC
        // fused for all M rows is not reused: every slice rotates its own rows (same FWHT, same bits).
        const int H = cfg_.hidden_size;
        for (int g = 0; g < q4_exact_row_slices(M); ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(M, g);
            launch_moe(lw, static_cast<uint16_t*>(x) + (size_t)sl.begin * H,
                       static_cast<uint16_t*>(out) + (size_t)sl.begin * H, sl.rows, /*x_rot_ready=*/false, true, expert_row_base + sl.begin);
        }
        return;
    }
    const bool m16_sp = exact_m1 && M > 8 && M <= kMaxSingleVerifyM && moe_m16_single_pass_ok(lw);
    if (exact_m1 && M > 8 && M <= kMaxSingleVerifyM && !m16_sp) {
        // Fallback when M=9..16 single-pass MoE is disabled (XE_NO_M16_SINGLE_PASS=1) or ineligible:
        // two <=8-row slices keep M=9..16 single-slot verify 0-ULP bit-exact with M=1 serial greedy.
        const int H = cfg_.hidden_size;
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mr = std::min(8, M - r0);
            void* xr = static_cast<uint16_t*>(x) + (size_t)r0 * H;
            void* yr = static_cast<uint16_t*>(out) + (size_t)r0 * H;
            launch_moe(lw, xr, yr, mr, /*x_rot_ready=*/false, /*exact_m1=*/false, expert_row_base + r0);
        }
        return;
    }
    const int H = cfg_.hidden_size;
    const int I = lw.sh_down.K;
    const int P = M * cfg_.top_k;
    const int moe_dec_max = m16_sp ? kMaxSingleVerifyM : 8;

    // MoE cache: this layer keeps K < num_experts expert slots; the routed kernels run on slot ids (decode)
    // or on host-built waves of <= K experts (prefill). Experts and slots never reach a recorded graph.
    const bool mc = lw.moe_cache_idx >= 0;
    if (mc && l0_.active_cl_ != l0_.cmdlist_) {
        throw std::runtime_error("Fail-closed: --moe-cache-slots cannot record a graph (routing is host-dependent)");
    }
    const void* ids_p = d_topk_ids_;
    const auto& eg = lw.exp_gate_up;
    const auto& ed = lw.exp_down;
    // W8A16 INT8 routed experts (int8_g128). The decode kernels index top_k expert slots per token.
    const bool eg_i8 = q4_is_i8_tier(eg);
    const bool ed_i8 = q4_is_i8_tier(ed);
    const bool cpu_cold_eligible = moe_cpu_cold_on_ && mc &&
        cpu_cold_moe_step_eligible(M, step_decode_rows_, cfg_.top_k) &&
        cpu_cold_moe_layer_eligible(eg.bits, ed.bits, eg_i8, ed_i8, cfg_.top_k, H, I, eg.K, eg.N, ed.N) &&
        moe_canary_base_ < 0 &&
        lw.moe_layer >= 0 && lw.moe_layer < (int)moe_cpu_cold_layers_.size() &&
        moe_cpu_cold_layers_[(size_t)lw.moe_layer].eligible;

    // 1. Wave 3B + W2 + T1b: Fused 257-row Router + Top-8 + X FWHT-128 rot (M=1 single-launch, -80 launches/tok!)
    static const bool disable_router_fuse = env_flag_on("XE_NO_MOE_ROUTER_FUSE");
    static const bool disable_bf16_fast_r = env_flag_on("XE_NO_BF16_FAST");
    static const bool moe_debug_env = (std::getenv("XE_MOE_DEBUG") != nullptr && std::string(std::getenv("XE_MOE_DEBUG")) == "1");
    const bool has_sh_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedGateProj)].active() ||
                             lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedUpProj)].active() ||
                             lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedDownProj)].active();
    const bool fold_sh_cand = (!cpu_cold_eligible && !has_sh_lora && !env_flag_on("XE_NO_MOE_SH_FOLD") && M <= moe_dec_max && lw.exp_gate_up.bits == 4 && lw.exp_down.bits == 4 &&
        lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
        lw.sh_gate_up.K == lw.exp_gate_up.K && lw.sh_gate_up.N == lw.exp_gate_up.N &&
        lw.sh_down.K == lw.exp_down.K && lw.sh_down.N == lw.exp_down.N &&
        (lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K)) ==
        (lw.exp_gate_up.signs ? lw.exp_gate_up.signs : signs_by_k_.at(lw.exp_gate_up.K)) &&
        (lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K)) ==
        (lw.exp_down.signs ? lw.exp_down.signs : signs_by_k_.at(lw.exp_down.K)));
    // The M=2..8 grouped-verify family uses [3 * moe_grp_stride_] (stride 64 for top_k <= 8, 128 for top_k <= 16).
    // The M=9..16 single-pass grouped family uses [4 * moe_grp_stride16_] (stride 128 for top_k <= 8, 256 for top_k <= 16).
    const bool top8 = (cfg_.top_k == 8 && cfg_.num_experts == 256);
    const int  gs   = m16_sp ? moe_grp_stride16_ : moe_grp_stride_;
    const bool routed_grp_x4 = (!fold_sh_cand && moe_grp_verify_ && M >= 2 && M <= moe_dec_max &&
                                lw.exp_gate_up.bits == 4 && lw.exp_gate_up.K == H && lw.exp_gate_up.N == 2 * I);
    const bool will_group =
        (fold_sh_cand && ((moe_bf16_xmx_ > 0 && M >= (moe_bf16_xmx_ >= 2 ? 1 : 2) && M <= moe_dec_max) ||
                          (moe_grp_verify_ && M >= 2 && M <= 8))) ||
        routed_grp_x4;
    if (M == 1 && !will_group && !disable_router_fuse && !disable_bf16_fast_r &&
        top8 && k_router_gemv_m1_ != nullptr && d_router_cnt_ != nullptr &&
        (H & 127) == 0 && H >= 1024 && H <= 8192) {
        const bool fuse_x_rot = (!x_rot_ready && (lw.exp_gate_up.bits == 4 || lw.exp_gate_up.bits == 3) &&
                                 lw.exp_gate_up.K == H);
        void* rsigns = fuse_x_rot ? (lw.exp_gate_up.signs ? lw.exp_gate_up.signs : signs_by_k_.at(H)) : nullptr;
        void* rx_dst = fuse_x_rot ? d_moe_x_rot_ : nullptr;
        l0_.launch(k_router_gemv_m1_, 65u, 1u, 1u, 256u, 1u, 1u,
                   x, lw.router_w, d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                   d_router_cnt_, rsigns, rx_dst, H);
        if (moe_debug_env && l0_.active_cl_ == l0_.cmdlist_) {
            uint32_t cnt_val = 0xdeadbeefu;
            l0_.d2h(&cnt_val, d_router_cnt_, sizeof(uint32_t));
            l0_.sync();
            if (cnt_val != 0u) throw std::runtime_error("Fail-closed: qwen4_router_gemv_topk8_m1 left router counter non-zero (" + std::to_string(cnt_val) + ")");
        }
        if (fuse_x_rot) x_rot_ready = true;
    } else if (m16_sp && will_group && !disable_router_fuse && !disable_bf16_fast_r &&
               top8 && k_router_gemv_grp_m16_ != nullptr && d_router_cnt_ != nullptr &&
               (H & 127) == 0 && H >= 1024 && H <= 8192) {
        const bool fuse_x_rot = (!x_rot_ready && (lw.exp_gate_up.bits == 4 || lw.exp_gate_up.bits == 3) &&
                                 lw.exp_gate_up.K == H);
        void* rsigns = fuse_x_rot ? (lw.exp_gate_up.signs ? lw.exp_gate_up.signs : signs_by_k_.at(H)) : nullptr;
        void* rx_dst = fuse_x_rot ? d_moe_x_rot_ : nullptr;
        l0_.launch(k_router_gemv_grp_m16_, 65u, 1u, 1u, 256u, 1u, 1u,
                   x, lw.router_w, d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, d_moe_grp_,
                   d_router_cnt_, rsigns, rx_dst, M, H);
        if (moe_debug_env && l0_.active_cl_ == l0_.cmdlist_) {
            uint32_t cnt_val = 0xdeadbeefu;
            l0_.d2h(&cnt_val, d_router_cnt_, sizeof(uint32_t));
            l0_.sync();
            if (cnt_val != 0u) throw std::runtime_error("Fail-closed: qwen4_router_gemv_topk8_group_m16 left router counter non-zero (" + std::to_string(cnt_val) + ")");
        }
        if (fuse_x_rot) x_rot_ready = true;
    } else if (M >= 2 && M <= 8 && will_group && !disable_router_fuse && !disable_bf16_fast_r &&
               top8 && k_router_gemv_grp_m8_ != nullptr && d_router_cnt_ != nullptr &&
               (H & 127) == 0 && H >= 1024 && H <= 8192) {
        const bool fuse_x_rot = (!x_rot_ready && (lw.exp_gate_up.bits == 4 || lw.exp_gate_up.bits == 3) &&
                                 lw.exp_gate_up.K == H);
        void* rsigns = fuse_x_rot ? (lw.exp_gate_up.signs ? lw.exp_gate_up.signs : signs_by_k_.at(H)) : nullptr;
        void* rx_dst = fuse_x_rot ? d_moe_x_rot_ : nullptr;
        l0_.launch(k_router_gemv_grp_m8_, 65u, 1u, 1u, 256u, 1u, 1u,
                   x, lw.router_w, d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, d_moe_grp_,
                   d_router_cnt_, rsigns, rx_dst, M, H);
        if (moe_debug_env && l0_.active_cl_ == l0_.cmdlist_) {
            uint32_t cnt_val = 0xdeadbeefu;
            l0_.d2h(&cnt_val, d_router_cnt_, sizeof(uint32_t));
            l0_.sync();
            if (cnt_val != 0u) throw std::runtime_error("Fail-closed: qwen4_router_gemv_topk8_group_m8 left router counter non-zero (" + std::to_string(cnt_val) + ")");
        }
        if (fuse_x_rot) x_rot_ready = true;
    } else {
        launch_bf16_linear(x, lw.router_w, d_router_logits_, M, cfg_.num_experts + 1, H);
        if (will_group && top8) {
            if (m16_sp) {
                l0_.launch(k_router_group_m16_, 1u, 1u, 1u, 256u, 1u, 1u,
                           d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, d_moe_grp_, M, cfg_.num_experts);
            } else {
                l0_.launch(k_router_group_m8_, 1u, 1u, 1u, 128u, 1u, 1u,
                           d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, d_moe_grp_, M, cfg_.num_experts);
            }
        } else if (top8) {
            l0_.launch(k_router_from_lg_, (uint32_t)M, 1, 1, 16, 1, 1,
                       d_router_logits_, x, lw.sh_gate_w, d_topk_ids_, d_topk_w_, d_sh_gate_, H);
        } else {
            // E <= 512, top_k <= 16: one 256-thread workgroup per token (Flash-Next E=512, top_k=10).
            if (k_router_gen_ == nullptr) {
                throw std::runtime_error("Fail-closed: checkpoint geometry (num_experts != 256 or top_k != 8) requires qwen4_router_topk_from_logits_gen, missing from the loaded kernel pack");
            }
            l0_.launch(k_router_gen_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, cfg_.num_experts, cfg_.top_k);
            if (will_group) l0_.launch(m16_sp ? k_moe_group_m16_ : k_moe_group_m8_, 1, 1, 1, (uint32_t)gs, 1, 1, d_topk_ids_, d_moe_grp_, P, cfg_.num_experts, cfg_.top_k);
        }
    }
    const int ue_layer = (lw.moe_layer >= 0) ? lw.moe_layer
                       : ((&lw >= layers_.data() && &lw < layers_.data() + layers_.size())
                          ? (int)(&lw - layers_.data()) : -1);
    if (ue_device_count_ && M <= max_decode_batch_ && !slice_in_flight_ &&
        d_ue_bitmap_ != nullptr && k_ue_mark_bitmap_ != nullptr &&
        ue_layer >= 0 && ue_layer < cfg_.num_layers) {
        l0_.launch(k_ue_mark_bitmap_, 1u, 1u, 1u, 16u, 1u, 1u,
                   d_topk_ids_, d_ue_bitmap_, ue_layer, P, cfg_.num_experts);
    } else if (ue_collect_ && !ue_device_count_ && M <= max_decode_batch_ && h_ue_ids_ != nullptr &&
               ue_layer >= 0 && ue_layer < cfg_.num_layers) {
        if (expert_row_base < 0 || expert_row_base + M > max_decode_batch_) {
            throw std::runtime_error("Fail-closed: unique-expert telemetry row slice exceeds the decode staging buffer");
        }
        int* dst = h_ue_ids_ + ((size_t)ue_layer * max_decode_batch_ + (size_t)expert_row_base) * cfg_.top_k;
        l0_.d2h(dst, d_topk_ids_, (size_t)P * sizeof(int));
        ue_seen_[(size_t)ue_layer] = 1;
    }
    void* eg_signs = eg.signs ? eg.signs : signs_by_k_.at(eg.K);
    void* sh_signs = lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K);
    void* ed_signs = ed.signs ? ed.signs : signs_by_k_.at(ed.K);
    void* sd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
    // Wave 4 D1-a: Fold shared expert into routed MoE decode kernels (-160 launches/step!)
    static const bool enable_sh_fold = !env_flag_on("XE_NO_MOE_SH_FOLD");
    const bool sh_fold = !cpu_cold_eligible && !has_sh_lora && enable_sh_fold && M <= moe_dec_max &&
        eg.bits == 4 && ed.bits == 4 && lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
        lw.sh_gate_up.K == eg.K && lw.sh_gate_up.N == 2 * I &&
        lw.sh_down.K == ed.K && lw.sh_down.N == ed.N &&
        sh_signs == eg_signs && sd_signs == ed_signs;
    // Breakthrough L1: ensure d_moe_x_rot_ is populated on device BEFORE the D2H readback.
    if (cpu_cold_eligible && !x_rot_ready) {
        l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                   x, eg_signs, d_moe_x_rot_, eg.K);
        x_rot_ready = true;
    }
    // Overlapped router readback (XE_MOE_ROUTE_OVERLAP=1): the standalone shared expert is queued before the host waits for the ids.
    const bool route_overlap = q4_moe_route_overlapped({moe_route_overlap_ && moe_route_ev_ok_, mc, M, step_decode_rows_, sh_fold,
                                                        l0_.has_copy_engine()});
    if (mc && M <= step_decode_rows_) {
        if (route_overlap) {
            // Decode / verify: queue the ids readback behind the router; the shared expert below is queued next and the host
            // waits for the readback after it (moe_cache_route_finish).
            moe_cache_route_begin(lw, M, cpu_cold_eligible);
            ids_p = d_slot_ids_;
        } else {
            // Decode / verify: read the ids back, map experts to slots, queue the missing experts on the copy engine.
            // The shared expert below runs while they copy; moe_cache_wait_loads() joins them before the routed kernels.
            moe_cache_route(lw, M, /*defer_loads=*/true, cpu_cold_eligible);
            ids_p = d_slot_ids_;
            // The fused router wrote the group table over expert ids; rebuild it over slot ids (same first-occurrence order).
            if (will_group) l0_.launch(m16_sp ? k_moe_group_m16_ : k_moe_group_m8_, 1, 1, 1, (uint32_t)gs, 1, 1, d_slot_ids_, d_moe_grp_, P, lw.exp_gate_up.E, cfg_.top_k);
        }
    }

    if ((eg_i8 || ed_i8) && (cfg_.top_k < 1 || cfg_.top_k > 16)) {
        // qwen4_i8_moe_decode mode 1 launches one subgroup per routed expert (16 * top_k <= 256 threads).
        throw std::runtime_error("Fail-closed: INT8 tier routed experts need 1 <= top_k <= 16 (got " +
                                 std::to_string(cfg_.top_k) + ")");
    }

    // Live B70 A/B: fused MoE GU+Had128 regressed M=1 (-3.0 tok/s) and M=8 verify (+0.24 ms); opt-in XE_MOE_GU_HAD_FUSE=1.
    static const bool enable_moe_gu_had = env_switch("XE_MOE_GU_HAD_FUSE", false);
    const bool fuse_moe_gu_had = (enable_moe_gu_had && (I & 127) == 0 && d_moe_gu_cnt_ != nullptr);
    if (sh_fold) {
        if (moe_deferred_idx_ >= 0) {
            // Fused kernels read the slots directly, so deferred copies cannot overlap the shared expert here.
            moe_cache_flush_deferred_loads();
            moe_cache_wait_loads();
        }
        const int R = P + M;
        const bool use_bf16_xmx =
            (moe_bf16_xmx_ == 2 && M >= 1 && M <= moe_dec_max) ||
            (moe_bf16_xmx_ == 1 && M >= 2 && M <= moe_dec_max);
        if (use_bf16_xmx && (eg.K & 127) == 0 && (ed.K & 127) == 0) {
            if (!will_group) l0_.launch(m16_sp ? k_moe_group_m16_ : k_moe_group_m8_, 1, 1, 1, (uint32_t)gs, 1, 1, d_topk_ids_, d_moe_grp_, P, eg.E, cfg_.top_k);
            if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                         x, eg_signs, d_moe_x_rot_, eg.K);
            if (m16_sp) {
                l0_.launch(k_moe_x4_gu_bf16_xmx_grp_m16_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                           d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                           d_moe_grp_, d_exp_act_, I, eg.K, M, cfg_.top_k, gs);
                l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                           d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
                l0_.launch(k_moe_x4_dn_bf16_xmx_grp_m16_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                           d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                           d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M, cfg_.top_k, gs);
                return;
            }
            if (fuse_moe_gu_had && k_moe_x4_gu_had128_bf16_xmx_grp_ != nullptr) {
                l0_.launch(k_moe_x4_gu_had128_bf16_xmx_grp_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                           d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                           d_moe_grp_, d_exp_act_, ed_signs, d_moe_act_rot_, d_moe_gu_cnt_, I, eg.K, M, cfg_.top_k, gs);
            } else {
                l0_.launch(k_moe_x4_gu_bf16_xmx_grp_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                           d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                           d_moe_grp_, d_exp_act_, I, eg.K, M, cfg_.top_k, gs);
                l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                           d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
            }
            l0_.launch(k_moe_x4_dn_bf16_xmx_grp_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                       d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M, cfg_.top_k, gs);
            return;
        }
        // Any M = 2..8 step (verify, MTP, short prefill tails): one weight pass per unique routed
        // expert, with the same per-row FP32 chains as _sh.
        if (moe_grp_verify_ && M >= 2 && M <= 8) {
            if (!will_group) l0_.launch(k_moe_group_m8_, 1, 1, 1, (uint32_t)gs, 1, 1, d_topk_ids_, d_moe_grp_, P, eg.E, cfg_.top_k);
            if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                         x, eg_signs, d_moe_x_rot_, eg.K);
            l0_.launch(k_moe_x4_gu_grp_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M, cfg_.top_k, gs);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                       d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
            l0_.launch(k_moe_x4_dn_grp_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                       d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M, cfg_.top_k, gs);
            return;
        }
        if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                     x, eg_signs, d_moe_x_rot_, eg.K);
        if (fuse_moe_gu_had && k_moe_x4_gu_had128_sh_ != nullptr) {
            l0_.launch(k_moe_x4_gu_had128_sh_, (uint32_t)((I + 15) / 16), (uint32_t)R, 1, 64, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                       d_topk_ids_, d_exp_act_, ed_signs, d_moe_act_rot_, d_moe_gu_cnt_, I, eg.K, eg.E, cfg_.top_k, P);
        } else {
            l0_.launch(k_moe_x4_gu_sh_, (uint32_t)((I + 15) / 16), (uint32_t)R, 1, 64, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                       d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k, P);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                       d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
        }
        // 1 SG per expert (shared + top_k routed = 9 SGs = 144 threads -> 1 wave, 0 idle SGs!).
        l0_.launch(k_moe_x4_dn_sh_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * (cfg_.top_k + 1)), 1, 1,
                   d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                   d_topk_ids_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, ed.E, P, cfg_.top_k);
        return;
    }

    // 2. Shared expert (Wave 3B: pre-rotate X ONCE for BOTH sh_gate_up AND routed MoE when M <= moe_dec_max!)
    //    An int8_had128 shared expert reuses that rotation (same signs, same K); int8_g128 never takes one.
    void* shared_x_rot = nullptr;
    if (M <= moe_dec_max && (eg.bits == 4 || eg.bits == 3)) {
        if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                     x, eg_signs, d_moe_x_rot_, eg.K);
        if (sh_signs == eg_signs && lw.sh_gate_up.K == eg.K) shared_x_rot = d_moe_x_rot_;
    }
    launch_linear(lw.sh_gate_up, x, d_sh_gu_, M, shared_x_rot, exact_m1);
    launch_lora_shared_gu(lw, x, M);

    // Track A3 Priority 2A: when sh_gate_up just ran W8A8 prefill (k_fwht128_actq_ -> d_xi8_/d_sx_) with the
    // exact same signs and K as routed exp_gate_up, bucket + gather into d_moe_xi8_/d_moe_sx_ immediately while
    // d_xi8_ is hot in L2 (before sh_down overwrites d_xi8_), eliminating 40 redundant k_fwht128_actq_ launches!
    const bool use_t128_pre = (M > 8 && M >= 256 && moe_tile128_kernel(eg) != nullptr && moe_tile128_kernel(ed) != nullptr);
    const bool sorted_inter_pre = ((I & 127) == 0 && I <= 2048) && (use_t128_pre || (!eg_i8 && !ed_i8));
    static const bool allow_inv_perm = !env_flag_on("XE_NO_MOE_INV_PERM");
    const bool use_inv_perm = (allow_inv_perm && !mc && use_t128_pre && (cfg_.num_experts + 1) <= 513 &&
                               (!ed_i8 || sorted_inter_pre) && k_moe_red_sh_inv_ != nullptr);
    bool pre_gathered_i8 = false;
    if (!mc && M > 8 && !eg_i8 && shared_x_rot == nullptr &&
        linear_writes_actq8_d_xi8(lw.sh_gate_up, M, shared_x_rot, exact_m1) &&
        sh_signs == eg_signs && lw.sh_gate_up.K == eg.K) {
        launch_moe_bucket(P, use_t128_pre ? 128 : 64, use_inv_perm);
        if (use_inv_perm && k_moe_gather_i8_tok_ != nullptr) {
            // One work-group per token row; InvPerm gives its top_k sorted destinations, so each
            // source row is fetched once per work-group instead of top_k times.
            l0_.launch(k_moe_gather_i8_tok_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, d_moe_inv_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
        } else {
            l0_.launch(k_moe_gather_i8_, (uint32_t)P, 1, 1, 16, 1, 1,
                       d_xi8_, d_sx_, d_moe_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
        }
        pre_gathered_i8 = true;
    }

    const bool has_sh_down_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedDownProj)].active();
    if (!has_sh_down_lora && q4_is_i8_tier(lw.sh_down) && lw.sh_down.had_block == 128 && (I & 127) == 0 && k_i8_silu_had_) {
        void* shd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
        // Live B70 A/B: fused SiLU+Had128 row decode regressed M=1 (-3.2 tok/s); opt-in XE_SILU_ROW_FUSE=1.
        static const bool no_silu_row_fuse = !env_switch("XE_SILU_ROW_FUSE", false);
        if (i8_tier_uses_w8a8_pre(lw.sh_down, M) && I <= 2048 && k_i8_silu_had_actq8_ != nullptr) {
            l0_.launch(k_i8_silu_had_actq8_, (uint32_t)M, 1, 1, (uint32_t)((I / 128) * 16), 1, 1,
                       d_sh_gu_, shd_signs, d_xi8_, d_sx_, I);
            launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M, d_xi8_);
        } else if (!no_silu_row_fuse && M <= 8 && I <= 1024 && i8_dec_ks_ == 0 &&
                   lw.sh_down.N < i8tiers::kDecWideN && (lw.sh_down.N & 15) == 0 &&
                   k_i8_silu_had_row_dec_ != nullptr) {
            l0_.launch(k_i8_silu_had_row_dec_, (uint32_t)(lw.sh_down.N / 16), 1u, 1u, 128u, 1u, 1u,
                       d_sh_gu_, shd_signs, lw.sh_down.q_pack, lw.sh_down.d_row, d_sh_out_,
                       M, lw.sh_down.N, I);
        } else {
            l0_.launch(k_i8_silu_had_, (uint32_t)(I / 128), (uint32_t)M, 1, 16, 1, 1, d_sh_gu_, shd_signs, d_sh_act_, I);
            launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M, d_sh_act_);
        }
    } else if (!has_sh_down_lora && !q4_is_i8_tier(lw.sh_down) && (I & 127) == 0 && I <= 2048 &&
               !env_flag_on("XE_NO_D1B") && linear_writes_actq8_d_xi8(lw.sh_down, M, nullptr, exact_m1) &&
               k_silu_mul_fwht128_actq_ != nullptr) {
        void* shd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
        l0_.launch(k_silu_mul_fwht128_actq_, (uint32_t)M, 1, 1, (uint32_t)((I / 128) * 16), 1, 1,
                   d_sh_gu_, shd_signs, d_xi8_, d_sx_, I);
        launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M, nullptr, exact_m1, d_xi8_, d_sx_);
    } else {
        l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1, d_sh_gu_, d_sh_act_, I);
        launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M, nullptr, exact_m1);
    }
    launch_lora_shared_down(lw, d_sh_out_, M);

    if (route_overlap) {
        // The shared expert is queued and running: wait for the router ids only, plan, queue the BCS copies, upload slot ids.
        moe_cache_route_finish(lw, M, cpu_cold_eligible);
        // The fused router wrote the group table over expert ids; rebuild it over slot ids (same first-occurrence order).
        if (will_group) l0_.launch(m16_sp ? k_moe_group_m16_ : k_moe_group_m8_, 1, 1, 1, (uint32_t)gs, 1, 1, d_slot_ids_, d_moe_grp_, P, lw.exp_gate_up.E, cfg_.top_k);
    }

    // Miss copies go out after the shared expert is queued, hiding their submit/DMA burst under that compute.
    moe_cache_flush_deferred_loads();

    if (mc) {
        if (M > step_decode_rows_) {
            moe_cache_prefill(lw, x, M, I, M >= 256 && moe_tile_kernel(eg, true) != nullptr && moe_tile_kernel(ed, true) != nullptr);
            l0_.launch(k_moe_red_sh_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_exp_out_, d_topk_w_, d_sh_out_, d_sh_gate_, out, H, cfg_.top_k);
            return;
        }
        moe_cache_wait_loads(); // the routed kernels below read the slots the copy engine just filled
    }

    // W8A16 INT8 routed experts (int8_g128): BF16 activations in, no actq8 pass, no shared-expert fold.
    // XeBit5.5 / 6.2 pair an XeBit4 gate_up with an int8_g128 down_proj, XeBit8.3 is int8_g128 throughout.
    // Wave 2A: Grouped routed XeBit4 verify for INT8-shared tiers (XeBit4.9 & XeBit6.1 gate_up; +10-12% DFlash!)
    if (routed_grp_x4 && !eg_i8) {
        if (m16_sp) {
            l0_.launch(k_moe_x4_gu_bf16_xmx_grp_routed_m16_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M);
            if (!ed_i8 && ed.bits == 4) {
                l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                           d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
                l0_.launch(k_moe_x4_dn_bf16_xmx_grp_routed_m16_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                           d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           d_sh_out_, ids_p, d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, ed.E, M);
                return;
            }
            if (ed_i8) {
                l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * cfg_.top_k), 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                           M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
                return;
            }
        }
        const bool use_fast_grp = moe_dec_fast_ && cfg_.top_k == 8 && gs == 64 &&
                                  (I & 15) == 0 && (ed.N & 15) == 0 && (eg.K & 127) == 0 && (ed.K & 127) == 0 &&
                                  k_moe_x4_gu_bf16_xmx_grp_routed_ != nullptr &&
                                  (!(!ed_i8 && ed.bits == 4) || k_moe_x4_dn_bf16_xmx_grp_routed_ != nullptr);
        if (use_fast_grp) {
            if (!ed_i8 && ed.bits == 4 && fuse_moe_gu_had && k_moe_x4_gu_had128_bf16_xmx_grp_routed_ != nullptr) {
                l0_.launch(k_moe_x4_gu_had128_bf16_xmx_grp_routed_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                           d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           d_moe_grp_, d_exp_act_, ed_signs, d_moe_act_rot_, d_moe_gu_cnt_, I, eg.K, M);
                l0_.launch(k_moe_x4_dn_bf16_xmx_grp_routed_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                           d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           d_sh_out_, ids_p, d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, ed.E, M);
                if (moe_cpu_cold_active_) moe_cpu_cold_finish(out, M, H);
                return;
            }
            l0_.launch(k_moe_x4_gu_bf16_xmx_grp_routed_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M);
            if (!ed_i8 && ed.bits == 4) {
                l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                           d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
                l0_.launch(k_moe_x4_dn_bf16_xmx_grp_routed_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                           d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           d_sh_out_, ids_p, d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, ed.E, M);
                if (moe_cpu_cold_active_) moe_cpu_cold_finish(out, M, H);
                return;
            }
            if (ed_i8) {
                l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * cfg_.top_k), 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                           M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
                return;
            }
        } else {
            l0_.launch(k_moe_x4_gu_grp_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_dummy_, d_dummy_, d_dummy_, nullptr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M, cfg_.top_k, gs);
            if (!ed_i8 && ed.bits == 4) {
                l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                           d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
                l0_.launch(k_moe_x4_dn_grp_routed_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                           d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           d_sh_out_, d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M, cfg_.top_k, gs);
                if (moe_cpu_cold_active_) moe_cpu_cold_finish(out, M, H);
                return;
            }
            if (ed_i8) {
                l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * cfg_.top_k), 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                           M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
                return;
            }
        }
    }

    if (M <= 8 && (eg_i8 || ed_i8)) {
        if (eg_i8) {
            l0_.launch(k_i8_moe_dec_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 64, 1, 1,
                       x, eg.q_pack, eg.d_row, d_topk_ids_, d_dummy_, d_dummy_, d_dummy_, d_exp_act_,
                       M, eg.N, eg.K, eg.E, cfg_.top_k, 0);
        } else {
            // d_moe_x_rot_ was already FWHT-128 rotated once above for the shared expert; reuse it!
            ze_kernel_handle_t kf_gu = (eg.bits == 3) ? k_moe_x3_gu_fast_ : k_moe_x4_gu_fast_;
            const bool use_fast_gu = moe_dec_fast_ && cfg_.top_k == 8 && kf_gu != nullptr && (I & 15) == 0 && (eg.K & 127) == 0;
            ze_kernel_handle_t kg = use_fast_gu ? kf_gu : ((eg.bits == 3) ? k_moe_x3_gu_prerot_ : k_moe_x4_gu_prerot_);
            l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, use_fast_gu ? 128u : 64u, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
        }
        if (ed_i8) {
            // down + weighted reduce + gated shared add: this launch writes `out` itself.
            l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * cfg_.top_k), 1, 1,
                       d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                       M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
            return;
        }
        ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_pair_ : k_moe_x4_pair_;
        int div1 = 1;
        l0_.launch(kd, (uint32_t)((ed.N + 31) / 32), (uint32_t)P, 1, 128, 1, 1,
                   d_exp_act_, ed_signs, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_topk_ids_, d_exp_out_, ed.N, ed.K, ed.E, div1);
    } else if (M <= 8 && (eg.bits == 4 || eg.bits == 3) && (ed.bits == 4 || ed.bits == 3)) {
        ze_kernel_handle_t kf_gu = (eg.bits == 3) ? k_moe_x3_gu_fast_ : k_moe_x4_gu_fast_;
        ze_kernel_handle_t kf_dn = (ed.bits == 3) ? k_moe_x3_dn_fast_ : (M >= 2 ? k_moe_x4_dn_fast_m2_ : k_moe_x4_dn_fast_);
        const bool use_fast_gu = moe_dec_fast_ && cfg_.top_k == 8 && kf_gu != nullptr && (I & 15) == 0 && (eg.K & 127) == 0;
        const bool use_fast_dn = moe_dec_fast_ && cfg_.top_k == 8 && kf_dn != nullptr && (ed.N & 15) == 0 && (ed.K & 127) == 0;
        if (use_fast_gu && eg.bits == 4 && ed.bits == 4 && fuse_moe_gu_had && k_moe_x4_gu_had128_fast_ != nullptr) {
            l0_.launch(k_moe_x4_gu_had128_fast_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128u, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       ids_p, d_exp_act_, ed_signs, d_moe_act_rot_, d_moe_gu_cnt_, I, eg.K, eg.E, cfg_.top_k);
        } else {
            ze_kernel_handle_t kg = use_fast_gu ? kf_gu : ((eg.bits == 3) ? k_moe_x3_gu_prerot_ : k_moe_x4_gu_prerot_);
            l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, use_fast_gu ? 128u : 64u, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       ids_p, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                       d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), d_moe_act_rot_, ed.K);
        }
        if (use_fast_dn) {
            const bool use_fast_dn_m2 = (ed.bits == 4 && M >= 2);
            l0_.launch(kf_dn, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, use_fast_dn_m2 ? 128u : 256u, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       ids_p, d_topk_w_, d_sh_out_, d_sh_gate_, out, ed.N, ed.K, ed.E);
        } else {
            ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_dn_red_ : k_moe_x4_dn_red_;
            l0_.launch(kd, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, (uint32_t)(16 * cfg_.top_k), 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       ids_p, d_topk_w_, d_sh_out_, d_sh_gate_, out, ed.N, ed.K, ed.E, cfg_.top_k);
        }
        if (moe_cpu_cold_active_) moe_cpu_cold_finish(out, M, H);
        return;
    } else if (M <= 8) {
        // XeBit3 / mixed-precision decode path
        ze_kernel_handle_t kg = (eg.bits == 3) ? k_moe_x3_gu_silu_ : k_moe_x4_gu_silu_;
        l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                   x, (eg.signs ? eg.signs : signs_by_k_.at(eg.K)), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
        ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_pair_ : k_moe_x4_pair_;
        int div1 = 1;
        l0_.launch(kd, (uint32_t)((ed.N + 31) / 32), (uint32_t)P, 1, 128, 1, 1,
                   d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_topk_ids_, d_exp_out_, ed.N, ed.K, ed.E, div1);
    } else {
        // Wave 2B Prefill: Fused 4-in-1 SLM bucketing + Expert-Stationary Tile128 (W4A8 & Zero-A_slm INT8)!
        int E = cfg_.num_experts;
        int B = E + 1;
        const bool use_t128 = use_t128_pre;
        int tile_sz = use_t128 ? 128 : 64;
        int max_tiles = P / tile_sz + B;
        if (!pre_gathered_i8) launch_moe_bucket(P, tile_sz, use_inv_perm);

        // Contiguous sorted intermediate [P, 2*I] -> [P, I] eliminates 16x redundant Perm gathers on INT8 down_proj!
        // qwen4_moe_silu_actq8_had128 runs one 128-block per subgroup, I % 128 == 0 and I <= 2048 (I = 640 -> 5 SGs).
        const bool sorted_inter = sorted_inter_pre;
        void* gu_perm = sorted_inter ? nullptr : d_moe_perm_;
        const int I_exp = ed.K;
        static const bool no_moe_fused_gu = env_flag_on("XE_NO_MOE_FUSED_GU");
        // Track 2: one stamped kernel per I, 128 <= I <= 512 by 128 (TP=1/2/4 of Qwen4-35B-A3B: I = 512/256/128).
        // Beyond that the work-group would need more than the 512 threads of a 256-GRF build: unfused path.
        const int gu_slot = (I >> 7) - 1;
        const bool fused_w4_gu_silu_q8 =
            !no_moe_fused_gu && (I & 127) == 0 && I >= 128 && I <= 512 &&
            k_moe_w4a8_gu_silu_[gu_slot] != nullptr &&
            sorted_inter && use_t128 &&
            !eg_i8 && !ed_i8 &&
            eg.bits == 4 && ed.bits == 4 &&
            eg.N == 2 * I && (eg.K & 63) == 0;
        const bool fused_w3_gu_silu_q8 =
            sorted_inter && moe_w3a8_fused_gu_ok(eg, ed, I_exp, use_t128);
        const bool fused_gu_silu_q8 = fused_w4_gu_silu_q8 || fused_w3_gu_silu_q8;

        if (eg_i8) {
            if (use_t128 && sorted_inter && eg.K <= H) {
                // Reuse d_exp_out_ ([P, H] BF16, free during gate_up!) as sorted BF16 input -> zero extra VRAM!
                l0_.launch(k_moe_gather_bf16_, (uint32_t)P, 1, 1, 128, 1, 1,
                           x, d_moe_perm_, d_exp_out_, eg.K, cfg_.top_k);
                l0_.launch(k_i8_moe_pre_t128_, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_out_, eg.q_pack, eg.d_row, gu_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_,
                           P, eg.N, eg.K, eg.E);
            } else {
                l0_.launch(k_i8_moe_pre_, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                           x, eg.q_pack, eg.d_row, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_,
                           eg.N, eg.K, eg.E, 3);
            }
        } else {
            if (!pre_gathered_i8) {
                l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, (eg.signs ? eg.signs : signs_by_k_.at(eg.K)), d_xi8_, d_sx_, eg.K);
                if (use_inv_perm && k_moe_gather_i8_tok_ != nullptr) {
                    l0_.launch(k_moe_gather_i8_tok_, (uint32_t)M, 1, 1, 128, 1, 1,
                               d_xi8_, d_sx_, d_moe_inv_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
                } else {
                    l0_.launch(k_moe_gather_i8_, (uint32_t)P, 1, 1, 16, 1, 1,
                               d_xi8_, d_sx_, d_moe_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
                }
            }
            if (fused_w3_gu_silu_q8) {
                // Fused XeBit3 gate_up + SiLU*up + FWHT-128 + INT8 actq8 -> OutXi8 in d_exp_gu_, OutSx in d_exp_act_
                launch_moe_w3a8_fused_gu(I_exp, (uint32_t)max_tiles,
                                         d_moe_xi8_, d_moe_sx_, eg,
                                         (ed.signs ? ed.signs : signs_by_k_.at(ed.K)),
                                         d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, d_exp_act_, P);
            } else if (fused_w4_gu_silu_q8) {
                // Fused gate_up + SiLU*up + FWHT-128 + INT8 actq8 -> OutXi8 in d_exp_gu_, OutSx in d_exp_act_ (zero extra VRAM)
                static const bool no_moe_fused_gu_v3 = env_flag_on("XE_NO_MOE_FUSED_GU_V3");
                ze_kernel_handle_t k_fgu = (!no_moe_fused_gu_v3 && k_moe_w4a8_gu_silu_v3_[gu_slot] != nullptr)
                                           ? k_moe_w4a8_gu_silu_v3_[gu_slot]
                                           : k_moe_w4a8_gu_silu_[gu_slot];
                l0_.launch(k_fgu, (uint32_t)(max_tiles * 2), 1, 1, (uint32_t)I, 1, 1,
                           d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           (ed.signs ? ed.signs : signs_by_k_.at(ed.K)),
                           d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, d_exp_act_, P, eg.K, eg.E);
            } else {
                ze_kernel_handle_t kmg = moe_tile_kernel(eg, use_t128);
                l0_.launch(kmg, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           gu_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, P, eg.N, eg.K, eg.E);
            }
        }

        if (!fused_gu_silu_q8) {
            const bool fused_silu_q8 = sorted_inter && !ed_i8;
            if (fused_silu_q8) {
                l0_.launch(k_moe_silu_actq8_, (uint32_t)P, 1, 1, (uint32_t)(I / 8), 1, 1,
                           d_exp_gu_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), gu_perm, d_moe_xi8_, d_moe_sx_, I);
            } else {
                if ((I & 7) == 0 && k_silu_mul_vec_ != nullptr) {
                    uint32_t lsz = (uint32_t)std::min(256, std::max(16, (I / 8 + 15) & ~15));
                    l0_.launch(k_silu_mul_vec_, (uint32_t)P, 1, 1, lsz, 1, 1, d_exp_gu_, d_exp_act_, I);
                } else {
                    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)P, 1, 256, 1, 1, d_exp_gu_, d_exp_act_, I);
                }
                if (!ed_i8) {
                    int div1 = 1;
                    l0_.launch(k_moe_actq8_, (uint32_t)P, 1, 1, 128, 1, 1,
                               d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), d_moe_perm_, d_moe_xi8_, d_moe_sx_, ed.K, div1);
                }
            }
        }
        void* dn_perm = use_inv_perm ? nullptr : d_moe_perm_;
        if (ed_i8) {
            if (use_t128 && sorted_inter) {
                l0_.launch(k_i8_moe_pre_t128_, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, dn_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_out_,
                           P, ed.N, ed.K, ed.E);
            } else {
                l0_.launch(k_i8_moe_pre_, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_out_,
                           ed.N, ed.K, ed.E, 0);
            }
        } else {
            void* dn_xi8 = fused_gu_silu_q8 ? d_exp_gu_ : d_moe_xi8_;
            void* dn_sx  = fused_gu_silu_q8 ? d_exp_act_ : d_moe_sx_;
            static const bool no_moe_tile256 = (std::getenv("XE_NO_MOE_TILE256") && std::atoi(std::getenv("XE_NO_MOE_TILE256")) != 0);
            if (!no_moe_tile256 && k_moe_w4a8_tile256_ != nullptr && use_t128 && ed.bits == 4 && ed.N >= 256) {
                l0_.launch(k_moe_w4a8_tile256_, (uint32_t)(max_tiles * ((ed.N + 255) / 256)), 1, 1, 256, 1, 1,
                           dn_xi8, dn_sx, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           dn_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_out_, P, ed.N, ed.K, ed.E);
            } else {
                ze_kernel_handle_t kmd = moe_tile_kernel(ed, use_t128);
                l0_.launch(kmd, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                           dn_xi8, dn_sx, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           dn_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_out_, P, ed.N, ed.K, ed.E);
            }
        }
    }

    // 4. Weighted reduce + gated shared add
    if (use_inv_perm) {
        if (cfg_.top_k == 8 && (H & 511) == 0 && k_moe_red_sh_inv_w_ != nullptr) {
            // Track 2: 16 sub-groups per work-group, each a contiguous 512-element chunk of the 9 rows of a
            // token (flat over M * H / 512 chunks), same per-element accumulation order as the kernel below.
            l0_.launch(k_moe_red_sh_inv_w_, (uint32_t)(((size_t)M * (H >> 9) + 15) / 16), 1u, 1u, 256, 1, 1,
                       d_exp_out_, d_moe_inv_perm_, d_topk_w_, d_sh_out_, d_sh_gate_, out, H, cfg_.top_k, M);
        } else {
            l0_.launch(k_moe_red_sh_inv_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_exp_out_, d_moe_inv_perm_, d_topk_w_, d_sh_out_, d_sh_gate_, out, H, cfg_.top_k);
        }
    } else {
        l0_.launch(k_moe_red_sh_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_exp_out_, d_topk_w_, d_sh_out_, d_sh_gate_, out, H, cfg_.top_k);
    }
}

// =========================================================================
// GPU LRU routed-expert cache (--moe-cache-slots)
// =========================================================================
VramBreakdown Qwen4Engine::vram_breakdown(int device_idx, uint64_t vision_vram_bytes, uint64_t drafter_vram_bytes) const {
    VramBreakdown b;
    b.device_idx = device_idx;
    b.usable_bytes = l0_.total_vram_bytes_;
    b.weights_bytes = vram_weights_bytes_;
    b.moe_cache_bytes = moe_slot_vram_bytes_;
    if (moe_slots_ > 0) {
        const char* pol = moe_rrip_ ? "rrip" : (moe_global_ ? "global" : "per-layer");
        b.moe_cache_note = std::to_string(moe_slots_) + " slots, " + pol;
    } else {
        b.moe_cache_note = "resident";
    }
    b.vision_vram_bytes = vision_vram_bytes;
    b.drafter_vram_bytes = drafter_vram_bytes;
    b.reserve_bytes = kv_unified_ ? vram_reserve_kv_pool_bytes(l0_.total_vram_bytes_) : vram_reserve_bytes();

    const uint64_t dev_alloc = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
    const uint64_t vmem_phys = l0_.vmem_physical_bytes();
    const uint64_t fixed_alloc = (dev_alloc >= vmem_phys) ? (dev_alloc - vmem_phys) : dev_alloc;
    const uint64_t accounted = b.weights_bytes + b.moe_cache_bytes + vram_static_kv_bytes_ +
                               b.vision_vram_bytes + b.drafter_vram_bytes;
    b.scratch_bytes = (fixed_alloc > accounted) ? (fixed_alloc - accounted) : 0ULL;

    if (kv_unified_ && l0_.vmem_ready()) {
        const uint64_t pool_cap = (uint64_t)l0_.vmem_max_chunks() * (uint64_t)l0_.vmem_chunk_bytes();
        const uint64_t headroom = (b.usable_bytes > fixed_alloc + b.reserve_bytes)
                                      ? (b.usable_bytes - fixed_alloc - b.reserve_bytes)
                                      : 0ULL;
        b.kv_pool_bytes = (headroom > 0) ? std::min(pool_cap, headroom) : pool_cap;
    } else {
        b.kv_pool_bytes = vram_static_kv_bytes_;
    }
    b.kv_note = q4_kv_layout_name(kv_layout_) + ", max_seq=" + std::to_string(max_seq_);
    return b;
}

std::string Qwen4Engine::moe_cache_summary() const {
    const auto& s = moe_stats_;
    char buf[1024];
    const double dec_total = (double)(s.hits + s.misses);
    const double pre_total = (double)(s.pre_hits + s.pre_misses);
    const double gib = 1073741824.0;
    std::snprintf(buf, sizeof(buf),
        "[moe-cache] slots=%d/%d VRAM=%.2f GiB pinned-host=%.2f GiB policy=%s classes=%zu | decode: hit %.1f%% (%llu/%llu) %.2f misses/token "
        "(all layers) over %llu tokens | prefill: %llu chunks %llu waves hit %.1f%% (%llu/%llu) | H2D %.2f GiB (decode %.2f, prefill %.2f) | stage %.1f ms route %.1f ms",
        moe_slots_, local_layers() * cfg_.num_experts, moe_slot_vram_bytes_ / gib, moe_pinned_bytes_ / gib,
        moe_rrip_ ? "rrip" : (moe_global_ ? "global" : "per-layer"), moe_classes_.size(),
        dec_total > 0 ? 100.0 * (double)s.hits / dec_total : 0.0, (unsigned long long)s.hits, (unsigned long long)dec_total,
        s.dec_tokens > 0 ? (double)s.misses / (double)s.dec_tokens : 0.0,
        (unsigned long long)s.dec_tokens, (unsigned long long)s.pre_chunks, (unsigned long long)s.pre_waves,
        pre_total > 0 ? 100.0 * (double)s.pre_hits / pre_total : 0.0, (unsigned long long)s.pre_hits, (unsigned long long)pre_total,
        s.bytes_h2d / gib, (s.bytes_h2d - s.bytes_h2d_pre) / gib, s.bytes_h2d_pre / gib, s.stage_ms, s.route_ms);
    std::string out = buf;
    {
        char rb[384];
        const double dec_bytes = (double)(s.bytes_h2d - s.bytes_h2d_pre);
        const double toks = (double)std::max<uint64_t>(s.dec_tokens, 1);
        std::snprintf(rb, sizeof(rb),
            "\n[moe-route] order=%s route-syncs=%llu (overlapped %llu) route-wait %.1f ms (%.1f us/sync) | decode H2D %.2f MiB/token | %llu copy cmds",
            moe_route_overlap_ ? "overlap" : "blocking", (unsigned long long)s.route_syncs, (unsigned long long)s.route_overlapped,
            s.route_ms, s.route_syncs > 0 ? 1000.0 * s.route_ms / (double)s.route_syncs : 0.0,
            dec_bytes / toks / 1048576.0, (unsigned long long)s.copy_cmds);
        out += rb;
    }
    if (moe_lend_) {
        const auto& ls = moe_lend_->stats();
        char lb[384];
        std::snprintf(lb, sizeof(lb),
            "\n[moe-kv-lend] lent %d slots now (max %d of %d) | %llu grows (+%llu slots), %llu reclaims (-%llu slots) | reserve %llu pages",
            moe_lend_->lent(), ls.max_lent, moe_lend_geom_->max_extra(), (unsigned long long)ls.grows, (unsigned long long)ls.slots_grown,
            (unsigned long long)ls.reclaims, (unsigned long long)ls.slots_reclaimed, (unsigned long long)moe_lend_->reserve_chunks());
        out += lb;
    }
    if (moe_tier_) {
        const auto& d = moe_tier_->stats_decode();
        const auto& p = moe_tier_->stats_prefill();
        char tb[768];
        std::snprintf(tb, sizeof(tb),
            "\n[moe-cache] tiers (%s I/O): tier-2 resident %d/%d, prefill admitted %llu | decode tier-2 hits %llu, tier-3 reads %llu (%.2f/token, %.2f GiB, %.0f ms) | prefill tier-2 hits %llu, "
            "tier-3 reads %llu (%.2f GiB, %.3f GiB/chunk, %.0f ms)",
            moe_io_mode_name(moe_tier_->mode()), moe_tier_->host().resident(), moe_tier_->host_slots(), (unsigned long long)p.t2_admits,
            (unsigned long long)d.t2_hits, (unsigned long long)d.t3_reads,
            s.dec_tokens > 0 ? (double)d.t3_reads / (double)s.dec_tokens : 0.0, d.t3_bytes / gib, d.t3_ms,
            (unsigned long long)p.t2_hits, (unsigned long long)p.t3_reads, p.t3_bytes / gib,
            s.pre_chunks > 0 ? p.t3_bytes / gib / (double)s.pre_chunks : 0.0, p.t3_ms);
        out += tb;
    }
    if (moe_cpu_cold_on_) {
        const auto& cs = moe_cpu_cold_stats_;
        char cb[512];
        const double eval_us = cs.cpu_evals > 0 ? (1000.0 * cs.cpu_eval_ms / (double)cs.cpu_evals) : 0.0;
        const double wait_us = cs.wait_calls > 0 ? (1000.0 * cs.cpu_wait_ms / (double)cs.wait_calls) : 0.0;
        std::snprintf(cb, sizeof(cb),
            "\n[moe-cpu-cold] mode=%s promote=%d threads=%d isa=%s | vram_hits=%llu cpu_evals=%llu bcs_promotions=%llu "
            "nvme_misses=%llu evictions_saved=%llu | eval=%.1f ms (%.1f us/eval) wait=%.1f ms (%.1f us/call)",
            cpu_cold_moe_mode_name(moe_cpu_cold_cfg_.mode), moe_cpu_cold_cfg_.promote_thresh,
            cpu_cold_pool_ ? cpu_cold_pool_->num_threads() : moe_cpu_cold_cfg_.threads,
            cpu_cold_isa_name(cpu_cold_pool_ ? cpu_cold_pool_->isa() : detect_cpu_cold_isa()),
            (unsigned long long)cs.vram_hits, (unsigned long long)cs.cpu_evals,
            (unsigned long long)cs.bcs_promotions, (unsigned long long)cs.nvme_misses,
            (unsigned long long)cs.vram_evictions_saved, cs.cpu_eval_ms, eval_us, cs.cpu_wait_ms, wait_us);
        out += cb;
    }
    return out;
}

void Qwen4Engine::init_moe_cache() {
    moe_cpu_cold_cfg_ = parse_cpu_cold_moe_config_from_env();
    const char* route_dump_path = std::getenv("XE_MOE_ROUTE_DUMP");
    if (!moe_opt_.enabled) {
        if (route_dump_path) throw std::runtime_error("Fail-closed: XE_MOE_ROUTE_DUMP records the expert-cache planner's input; it needs --moe-cache-slots <N> (N < 256)");
        return;
    }
    constexpr uint64_t GiB = 1ULL << 30;
    const int E = cfg_.num_experts;
    const int H = cfg_.hidden_size;
    const SafetensorsStore& st = *moe_store_;
    const int n_layers = local_layers();   // this stage's layers; per-layer arrays below are indexed locally (0 = layer_begin_)
    const int L0 = layer_begin_;
    if (route_dump_path) moe_route_dump_.open(route_dump_path, (uint32_t)n_layers, (uint32_t)E, (uint32_t)cfg_.top_k);   // unwritable path: fail before the weights load

    // 1. Fail-closed census. Verified formats (gate_up bits / down bits): XeBit3 (3/3), XeBit4.3 (3/4), XeBit4.9 (4/4).
    // Every tensor is moved as opaque per-expert byte ranges (q_pack, u_pack, d_row, bias_corr; sizes read from the checkpoint
    // headers), so the 3-bit layout (q_pack [E, 3K/32, N], u_pack [E, K/64, N]) needs no format-specific copy code.
    // top_k: the decode planner holds P = M * top_k <= MoeDecodePlan::kMaxPairs (64) pairs, so the engine caps max_decode_batch_
    // at 64 / top_k when the cache is on (6 rows for top_k = 10). Larger steps take the prefill planner. The routed decode and
    // prefill kernels, the router and the group tables take top_k at launch (top_k <= 16).
    if (cfg_.top_k < 1 || cfg_.top_k > 16) throw std::runtime_error("Fail-closed: --moe-cache-slots needs 1 <= top_k <= 16 (got " + std::to_string(cfg_.top_k) + ")");
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[L0 + l];
        const int I = lw.sh_down.K;
        const bool ok_bits = moe_cache_bits_supported(lw.exp_gate_up.bits, lw.exp_down.bits);
        if (!ok_bits || lw.exp_gate_up.E != E || lw.exp_down.E != E || lw.exp_gate_up.K != H || lw.exp_gate_up.N != 2 * I ||
            (I & 127) != 0 || I > 2048) {   // qwen4_moe_silu_actq8_had128: one 128-block per sub-group, I/8 threads, I <= 2048
            throw std::runtime_error("Fail-closed: --moe-cache-slots supports XeBit3 (3b/3b), XeBit4.3 (3b/4b) and XeBit4.9 (4b/4b) routed experts only; layer " +
                                     std::to_string(L0 + l) + " has gate_up bits=" + std::to_string(lw.exp_gate_up.bits) +
                                     " down bits=" + std::to_string(lw.exp_down.bits));
        }
        const bool fold = !env_flag_on("XE_NO_MOE_SH_FOLD") && lw.exp_gate_up.bits == 4 && lw.exp_down.bits == 4 &&
                          lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4;
        if (fold) {
            throw std::runtime_error("Fail-closed: --moe-cache-slots does not support the shared-expert-fold tier (4-bit shared expert) at layer " +
                                     std::to_string(L0 + l) + "; its fused kernels are not verified on slot ids");
        }
    }

    // 2. Per-expert byte census (read from the checkpoint headers, nothing is copied yet) and one signature per layer:
    //    layers with equal signatures share one residency class (one slab set, one planner). Victims never cross classes.
    struct Tens { Q4MoE* m; void** dev; std::string name; size_t per_expert; };
    std::vector<std::vector<Tens>> plan(n_layers);
    std::vector<MoeCpuColdLayerMap> cold_maps(n_layers);
    std::vector<std::string> sig(n_layers);
    uint64_t bytes_per_expert_all_layers = 0;
    for (int l = 0; l < n_layers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(L0 + l) + ".mlp.experts.";
        auto& lw = layers_[L0 + l];
        auto& cm = cold_maps[(size_t)l];
        for (int which = 0; which < 2; ++which) {
            Q4MoE& m = which == 0 ? lw.exp_gate_up : lw.exp_down;
            const std::string base = lp + (which == 0 ? "gate_up_proj" : "down_proj");
            sig[l] += std::string(which == 0 ? "gu" : "dn") + ":" + std::to_string(m.bits) + "/" + std::to_string(m.group_size) + "/" +
                      std::to_string(m.had_block) + "/" + std::to_string(m.K) + "/" + std::to_string(m.N) + "|";
            const struct { const char* suffix; void** slot; int* map_idx; } parts[] = {
                {".q_pack",    &m.q_pack,    which == 0 ? &cm.gu_w : &cm.dn_w},
                {".u_pack",    &m.u_pack,    which == 0 ? &cm.gu_u : &cm.dn_u},
                {".d_row",     &m.d_row,     which == 0 ? &cm.gu_d : &cm.dn_d},
                {".bias_corr", &m.bias_corr, which == 0 ? &cm.gu_b : &cm.dn_b},
            };
            for (const auto& part : parts) {
                if (!st.has(base + part.suffix)) continue;
                const auto& tv = st.get(base + part.suffix);
                if (tv.nbytes % (size_t)E != 0) throw std::runtime_error("Fail-closed: " + base + part.suffix + " is not expert-major");
                *part.map_idx = (int)plan[l].size();
                plan[l].push_back({&m, part.slot, base + part.suffix, tv.nbytes / (size_t)E});
                sig[l] += std::string(part.suffix) + "=" + std::to_string(tv.nbytes / (size_t)E) + ";";
                bytes_per_expert_all_layers += tv.nbytes / (size_t)E;
            }
        }
    }
    const uint64_t pinned_store_bytes = bytes_per_expert_all_layers * (uint64_t)E;
    std::vector<std::vector<int>> groups;   // class -> model layers, in order of first appearance
    {
        std::map<std::string, size_t> by_sig;
        for (int l = 0; l < n_layers; ++l) {
            auto it = by_sig.find(sig[l]);
            if (it == by_sig.end()) { it = by_sig.emplace(sig[l], groups.size()).first; groups.emplace_back(); }
            groups[it->second].push_back(l);
        }
    }

    // 3. Pick the slot count. Everything allocated so far (non-MoE weights, KV, arena, MTP experts) is in alloc_device_bytes_.
    //    --moe-cache-slots N = slots per layer-equivalent: class c gets S = N * L_c (per-layer policy adds the float on top,
    //    so quota == N exactly as in the one-buffer-per-layer layout). auto spends all free VRAM: S = floor(free / slot bytes).
    const uint64_t total = l0_.total_vram_bytes_;
    const uint64_t used = l0_.alloc_device_bytes_;
    const uint64_t margin = vram_reserve_bytes() + moe_opt_.reserve_bytes + (64ULL << 20); // driver reserve + Vision/DFlash + slack
    const uint64_t free_bytes = total > used + margin ? total - used - margin : 0;
    const bool full_fits = free_bytes >= pinned_store_bytes;
    const bool global = moe_opt_.global;
    const bool rrip = moe_opt_.rrip;
    int N = moe_opt_.slots;
    if (N == 0 && full_fits) N = E;
    if (N >= E) {
        if (!full_fits) {
            throw std::runtime_error("Fail-closed: --moe-cache-slots " + std::to_string(N) + " keeps all " + std::to_string(E) +
                                     " experts resident but they need " + std::to_string(pinned_store_bytes / (double)GiB).substr(0, 5) +
                                     " GiB and only " + std::to_string(free_bytes / (double)GiB).substr(0, 5) + " GiB is free");
        }
        // Everything fits: load the stock monolithic layout. Zero overhead, graph replay stays on.
        const i8tiers::I8TierTable no_i8;
        MoeLoadStage moe_load_stage(l0_);
        for (int l = 0; l < n_layers; ++l) {
            const std::string lp = "model.language_model.layers." + std::to_string(L0 + l) + ".mlp.experts.";
            if (l > 0) st.drop_pages();
            layers_[L0 + l].exp_gate_up = load_q4_moe(l0_, st, lp + "gate_up_proj", E, H, 2 * cfg_.moe_intermediate_size, no_i8, &moe_load_stage);
            layers_[L0 + l].exp_down    = load_q4_moe(l0_, st, lp + "down_proj",    E, cfg_.moe_intermediate_size, H,  no_i8, &moe_load_stage);
        }
        if (route_dump_path) throw std::runtime_error("Fail-closed: XE_MOE_ROUTE_DUMP needs a partial cache, but all experts fit; pass --moe-cache-slots <N> with N < " + std::to_string(E));
        moe_slots_ = 0;
        moe_owned_store_.reset();
        moe_store_ = nullptr;
        std::fprintf(stderr, "[moe-cache] all %d experts fit (%.2f GiB of %.2f GiB free): stock resident path, graph replay on\n",
                     E, pinned_store_bytes / (double)GiB, free_bytes / (double)GiB);
        if (moe_opt_.kv_lend || !moe_opt_.hot_profile.empty()) {
            std::fprintf(stderr, "[moe-cache] every expert is resident: --moe-kv-lend and --moe-hot-profile have nothing to do\n");
        }
        return;
    }
    if (const char* w = std::getenv("XE_MOE_WAVE")) {
        const int v = std::atoi(w);
        if (v != 16 && v != 32 && v != 64) throw std::runtime_error("XE_MOE_WAVE must be 16, 32 or 64 (got '" + std::string(w) + "')");
        moe_wave_ = v;
    }
    const int F = 2 * moe_wave_;
    const double n_real = (double)free_bytes / (double)bytes_per_expert_all_layers;
    std::vector<int> S_cls(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        const int Lc = (int)groups[c].size();
        S_cls[c] = N > 0 ? N * Lc + (global ? 0 : F) : (int)std::floor(n_real * Lc);
        // A slab is one allocation: S * per_expert must fit the device's maxMemAllocSize (L0, not clinfo).
        if (l0_.max_alloc_bytes_ > 0) {
            uint64_t cap = UINT64_MAX;
            for (const auto& t : plan[groups[c][0]]) cap = std::min<uint64_t>(cap, l0_.max_alloc_bytes_ / t.per_expert);
            if ((uint64_t)S_cls[c] > cap) {
                std::fprintf(stderr, "[moe-cache] class %zu: slab limit: %d slots would need a %.2f GiB allocation, device maxMemAllocSize is %.2f GiB; "
                                     "S capped to %llu\n", c, S_cls[c], (double)S_cls[c] * (double)plan[groups[c][0]][0].per_expert / (double)GiB,
                             l0_.max_alloc_bytes_ / (double)GiB, (unsigned long long)cap);
                S_cls[c] = (int)cap;
            }
        }
        try {
            MoeResidency probe(Lc, E, S_cls[c], moe_wave_, global, -1, rrip);   // validates the minimum for this policy
        } catch (const std::invalid_argument& ex) {
            char buf[1024];
            std::snprintf(buf, sizeof(buf),
                "Fail-closed: --moe-cache-slots %s gives S=%d slots for %d layers (%.1f per layer) under --moe-cache-policy %s: %s. "
                "Free VRAM after weights, KV and arena is %.2f GiB; one slot across %d layers costs %.1f MiB. "
                "Free more VRAM: --no-vision, --no-mtp, a smaller --max-seq, --prefill-chunk 1024 (or 512), or --tp 2. "
                "See docs/CASCADIA.md.",
                moe_opt_.slots == 0 ? "auto" : std::to_string(moe_opt_.slots).c_str(), S_cls[c], Lc, (double)S_cls[c] / Lc,
                rrip ? "rrip" : (global ? "global" : "per-layer"), ex.what(), free_bytes / (double)GiB, n_layers, bytes_per_expert_all_layers / 1048576.0);
            throw std::runtime_error(buf);
        }
    }
    // 4. Host side. Full mirror: every routed expert pinned in host RAM, one array per (layer, tensor). Capped (--moe-host-gb
    //    below the routed size, or auto without the RAM for a mirror): tier 2 = a pinned LRU of whole experts filled by decode
    //    misses, tier 3 = reads from the checkpoint shards, and a bounce ring of 2W slots for prefill misses.
    const uint64_t mem_avail = mem_available_bytes();
    const uint64_t mirror_need = pinned_store_bytes + 4 * GiB;
    const double host_gb = moe_opt_.host_gb;
    const bool full_mirror = host_gb < 0 ? mem_avail >= mirror_need : (uint64_t)(host_gb * (double)GiB) >= pinned_store_bytes;
    if (full_mirror && mem_avail < mirror_need) {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
            "Fail-closed: --moe-host-gb %.2f keeps the full routed mirror (%.2f GiB) but MemAvailable is %.2f GiB and the mirror needs 4 GiB headroom. "
            "Lower --moe-host-gb to cap tier 2 (the rest is read from the checkpoint) or free host RAM.",
            host_gb, pinned_store_bytes / (double)GiB, mem_avail / (double)GiB);
        throw std::runtime_error(buf);
    }
    const int ring_slots = 2 * moe_wave_;
    int host_slots = 0;
    size_t slot_bytes = 0;
    if (!full_mirror) {
        size_t slot_max = 0;
        for (int l = 0; l < n_layers; ++l) {
            size_t b = 0;
            for (const auto& t : plan[l]) b += moe_row_region_bytes(t.per_expert);
            slot_max = std::max(slot_max, b);
        }
        slot_bytes = moe_align_up(slot_max);
        const uint64_t ring_bytes = (uint64_t)ring_slots * slot_bytes;
        const uint64_t avail_t2 = mem_avail > 4 * GiB + ring_bytes ? mem_avail - 4 * GiB - ring_bytes : 0;
        if (host_gb >= 0 && (uint64_t)(host_gb * (double)GiB) > avail_t2) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                "Fail-closed: --moe-host-gb %.2f needs more pinned host RAM than is available: MemAvailable %.2f GiB minus 4 GiB headroom minus the %.2f GiB bounce ring leaves %.2f GiB.",
                host_gb, mem_avail / (double)GiB, ring_bytes / (double)GiB, avail_t2 / (double)GiB);
            throw std::runtime_error(buf);
        }
        const uint64_t want = host_gb < 0 ? avail_t2 : (uint64_t)(host_gb * (double)GiB);
        host_slots = (int)std::min<uint64_t>(want / slot_bytes, (uint64_t)n_layers * E);
        if (host_slots < E + 64) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                "Fail-closed: tier 2 would hold %d experts (%.2f GiB of %.2f MiB slots) but needs at least %d (one layer of sources plus one decode step). "
                "Raise --moe-host-gb or free host RAM (MemAvailable %.2f GiB).",
                host_slots, want / (double)GiB, slot_bytes / 1048576.0, E + 64, mem_avail / (double)GiB);
            throw std::runtime_error(buf);
        }
    }
    moe_host_.assign(n_layers, {});
    moe_tensors_.assign(n_layers, {});
    moe_init_src_.assign(n_layers, {});
    const bool want_cpu_cold = (moe_cpu_cold_cfg_.mode != CpuColdMoeMode::Off);
    for (int l = 0; l < n_layers; ++l) {
        for (const auto& t : plan[l]) {
            const auto& tv = st.get(t.name);
            if (full_mirror) {
                uint8_t* host = static_cast<uint8_t*>(
                    want_cpu_cold ? l0_.alloc_host_cached(tv.nbytes, 4096) : l0_.alloc_host(tv.nbytes, 4096));
                std::memcpy(host, tv.data, tv.nbytes);
                moe_host_[l].push_back(host);
                moe_init_src_[l].push_back(host);
                moe_pinned_bytes_ += tv.nbytes;
            } else {
                moe_init_src_[l].push_back(tv.data);   // the mapped checkpoint, valid until the store is released below
            }
            moe_tensors_[l].push_back({t.dev, t.per_expert});
        }
        if (full_mirror && l > 0) st.drop_pages();
    }
    if (!full_mirror) {
        std::vector<std::vector<MoeColdRow>> cold(n_layers);
        for (int l = 0; l < n_layers; ++l)
            for (const auto& t : plan[l]) {
                const auto& tv = st.get(t.name);
                cold[l].push_back({tv.file_idx, tv.file_off, t.per_expert});
            }
        std::vector<std::string> shards;
        for (size_t i = 0; i < st.num_files(); ++i) shards.push_back(st.file_path((uint32_t)i));
        const char* no_zex_env = std::getenv("XE_MOE_NO_ZEX_IMPORT");
        const bool use_zex_import = !(no_zex_env != nullptr && std::string(no_zex_env) == "1");
        MoeTierStore::AllocHost alloc_imported;
        MoeTierStore::FreeHost free_imported;
        if (use_zex_import) {
            alloc_imported = [this](size_t n) { return static_cast<uint8_t*>(l0_.alloc_imported_host(n)); };
            free_imported = [this](uint8_t* p, size_t n) { l0_.free_imported_host(p, n); };
        }
        moe_tier_ = std::make_unique<MoeTierStore>(
            E, std::move(cold), shards, host_slots, ring_slots,
            [this, want_cpu_cold](size_t n) {
                return static_cast<uint8_t*>(want_cpu_cold ? l0_.alloc_host_cached(n, 4096) : l0_.alloc_host(n, 4096));
            },
            st.get(plan[0][0].name).data, 8, std::getenv("XE_MOE_IO_MODE"),
            alloc_imported, free_imported);
        if (moe_tier_->slot_bytes() != slot_bytes) throw std::logic_error("init_moe_cache: slot_bytes mismatch");
        moe_pinned_bytes_ += (uint64_t)(host_slots + ring_slots) * slot_bytes;
    }
    moe_global_ = global;
    moe_rrip_ = rrip;
    moe_debug_ = std::getenv("XE_MOE_DEBUG") != nullptr && std::string(std::getenv("XE_MOE_DEBUG")) == "1";
    moe_build_classes(groups, S_cls, global, rrip);
    use_graph_replay_ = false; // slot ids depend on this step's router output: every step runs on the immediate list
    // 2 * kMaxWaves events for prefill waves (load + done), plus one for the decode router readback (moe_ev_route).
    moe_route_ev_ok_ = l0_.init_copy_engine(2 * MoeResidency::kMaxWaves + 1);
    if (!moe_route_ev_ok_) {
        std::fprintf(stderr, "[moe-cache] no copy-only engine on this device: expert uploads run on the compute list (no overlap)\n");
    }
    moe_route_overlap_ = q4_moe_route_parse_switch("XE_MOE_ROUTE_OVERLAP", std::getenv("XE_MOE_ROUTE_OVERLAP"), false);

    // 5. Pinned staging + slot-id buffer. Decode uses P <= 64 pairs; prefill plans a whole chunk.
    const int P_max = max_batch_ * cfg_.top_k;
    const int max_tiles = P_max / 32 + E + 1;
    d_slot_ids_  = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.top_k * sizeof(int), 64);
    h_topk_ids_  = static_cast<int*>(l0_.alloc_host((size_t)P_max * sizeof(int), 64));
    h_slot_ids_  = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * cfg_.top_k * sizeof(int), 64));
    h_moe_perm_  = static_cast<int*>(l0_.alloc_host((size_t)P_max * sizeof(int), 64));
    h_moe_tiles_ = static_cast<int*>(l0_.alloc_host((size_t)max_tiles * 3 * sizeof(int), 64));
    h_moe_nt_    = static_cast<int*>(l0_.alloc_host(64 * sizeof(int), 64));

    // 6. Slabs above 4 GiB - 64 KiB are new for these AOT kernel modules (built without
    //    -cl-intel-greater-than-4GB-buffer-required). Prove the top of every such slab reads the same as the bottom
    //    through the real decode / verify / prefill kernels; otherwise regroup the layers so each slab fits below 4 GiB.
    constexpr uint64_t kSlabLimit = (4ULL << 30) - (64ULL << 10);
    auto slab_bytes = [&](const MoeClass& mc) {
        uint64_t m = 0;
        for (const auto& t : mc.tensors) m = std::max<uint64_t>(m, (uint64_t)mc.S * t.per_expert);
        return m;
    };
    bool any_big = false;
    for (const auto& mc : moe_classes_) any_big = any_big || slab_bytes(mc) > kSlabLimit;
    const bool force_groups = env_flag_on("XE_MOE_FORCE_LAYER_GROUPS");
    if (any_big || force_groups) {
        std::string why;
        const bool ok = !force_groups && moe_canary(why);
        if (ok) {
            std::fprintf(stderr, "[moe-cache] >4 GiB canary passed: %s\n", why.c_str());
        } else {
            std::fprintf(stderr, "[moe-cache] >4 GiB canary %s: regrouping layers so every slab is <= 4 GiB - 64 KiB\n",
                         force_groups ? "skipped (XE_MOE_FORCE_LAYER_GROUPS)" : ("failed (" + why + ")").c_str());
            std::vector<std::vector<int>> g2;
            std::vector<int> s2;
            uint64_t new_vram = 0;
            for (const auto& mc : moe_classes_) {
                const uint64_t big = slab_bytes(mc);
                const int G = (int)std::max<uint64_t>(1, (big + kSlabLimit - 1) / kSlabLimit);
                const int Lc = (int)mc.layers.size();
                if (G > Lc) throw std::runtime_error("Fail-closed: a class of " + std::to_string(Lc) + " layers cannot be split into " + std::to_string(G) + " slab groups");
                const int F_grp = 2 * moe_wave_;
                uint64_t pe = 0;
                for (const auto& t : mc.tensors) pe = std::max<uint64_t>(pe, t.per_expert);
                const int cap_slots = (int)std::min<uint64_t>((uint64_t)INT32_MAX, kSlabLimit / pe);
                for (int g = 0; g < G; ++g) {
                    const int a = Lc * g / G, b = Lc * (g + 1) / G;
                    const int Lg = b - a;
                    g2.emplace_back(mc.layers.begin() + a, mc.layers.begin() + b);
                    int sg = 0;
                    if (global) {
                        sg = (int)((int64_t)mc.S * Lg / Lc);
                    } else {
                        const int K_split = (mc.S > G * F_grp) ? (mc.S - G * F_grp) / Lc : 0;
                        const int K_eff = std::max(K_split, MoeResidency::kMaxDecodePairs);
                        sg = K_eff * Lg + F_grp;
                    }
                    sg = std::min(sg, cap_slots);
                    s2.push_back(sg);
                    for (const auto& t : mc.tensors) new_vram += (uint64_t)sg * t.per_expert;
                }
            }
            if (new_vram > free_bytes) {
                throw std::runtime_error("Fail-closed: MoE layer-group fallback needs " + std::to_string(new_vram / (1ULL << 20)) +
                                         " MiB of VRAM, exceeding the " + std::to_string(free_bytes / (1ULL << 20)) +
                                         " MiB free before cache allocation");
            }
            for (size_t c = 0; c < g2.size(); ++c) {
                try { MoeResidency probe((int)g2[c].size(), E, s2[c], moe_wave_, global, -1, rrip); }
                catch (const std::invalid_argument& ex) {
                    throw std::runtime_error(std::string("Fail-closed: layer-group fallback slab too small: ") + ex.what());
                }
            }
            moe_build_classes(g2, s2, global, rrip);
        }
        moe_stats_ = MoeStats{};
        moe_clock_ = moe_clock_cur_ = 0;
    }

    if (moe_opt_.kv_lend) moe_kv_lend_init();
    if (!moe_opt_.hot_profile.empty()) moe_hot_init(sig);   // reads moe_init_src_: before the mapping is released

    // The checkpoint mapping is no longer needed: the pinned mirror holds every routed expert, or tier 3 reads the shards by fd.
    moe_init_src_.clear();
    moe_owned_store_.reset();
    moe_store_ = nullptr;

    // Breakthrough L1: Opt-in CPU+GPU hybrid cold-expert MoE initialization (zero threads / buffers when OFF).
    if (want_cpu_cold) {
        int eligible_layers = 0;
        int max_I = 0;
        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[L0 + l];
            auto& cm = cold_maps[(size_t)l];
            const auto& eg = lw.exp_gate_up;
            const auto& ed = lw.exp_down;
            const bool ok = cpu_cold_moe_layer_eligible(eg.bits, ed.bits, q4_is_i8_tier(eg), q4_is_i8_tier(ed),
                                                        cfg_.top_k, H, ed.K, eg.K, eg.N, ed.N) &&
                            cm.gu_w >= 0 && cm.gu_u >= 0 && cm.gu_d >= 0 &&
                            cm.dn_w >= 0 && cm.dn_u >= 0 && cm.dn_d >= 0;
            if (!ok) continue;
            if (tp_size_ > 1 && ed.signs != nullptr) {
                auto it = host_signs_by_k_.find(cfg_.moe_intermediate_size);
                if (it == host_signs_by_k_.end() ||
                    (size_t)(tp_rank_ * moe_i_local_ + ed.K) > it->second.size()) {
                    throw std::runtime_error("Fail-closed: missing host Hadamard signs for TP MoE down_proj");
                }
                cm.ed_signs = it->second.data() + tp_rank_ * moe_i_local_;
            } else {
                auto it = host_signs_by_k_.find(ed.K);
                if (it == host_signs_by_k_.end() || (size_t)ed.K > it->second.size()) {
                    throw std::runtime_error("Fail-closed: missing host Hadamard signs for MoE down_proj K=" +
                                             std::to_string(ed.K));
                }
                cm.ed_signs = it->second.data();
            }
            cm.gu_bits = eg.bits;
            cm.dn_bits = ed.bits;
            cm.eligible = true;
            ++eligible_layers;
            max_I = std::max(max_I, ed.K);
        }
        if (eligible_layers > 0) {
            const int cpu_max_m = std::max(8, max_decode_batch_);
            h_cpu_x_rot_   = static_cast<uint16_t*>(l0_.alloc_host_cached((size_t)cpu_max_m * (size_t)H * sizeof(uint16_t), 64));
            h_cpu_topk_w_  = static_cast<float*>(l0_.alloc_host_cached((size_t)cpu_max_m * (size_t)cfg_.top_k * sizeof(float), 64));
            h_cpu_moe_out_ = static_cast<uint16_t*>(l0_.alloc_host_cached((size_t)cpu_max_m * (size_t)H * sizeof(uint16_t), 64));
            d_cpu_moe_out_ = l0_.alloc_device((size_t)cpu_max_m * (size_t)H * sizeof(uint16_t), 64);
            moe_cpu_cold_tracker_.init(n_layers, E, moe_cpu_cold_cfg_.promote_thresh);
            cpu_cold_pool_ = std::make_unique<CpuColdMoePool>(
                moe_cpu_cold_cfg_.threads, H, max_I, moe_cpu_cold_cfg_.mode);
            moe_cpu_cold_layers_ = std::move(cold_maps);
            moe_cpu_cold_stats_ = CpuColdStats{};
            moe_cpu_cold_on_ = true;
            std::fprintf(stderr,
                "[moe-cpu-cold] enabled: mode=%s promote=%d threads=%d (%d workers) isa=%s eligible=%d/%d layers "
                "(opt-in low-VRAM throughput mode; outside strict ndiff=0 contract)\n",
                cpu_cold_moe_mode_name(moe_cpu_cold_cfg_.mode), moe_cpu_cold_cfg_.promote_thresh,
                cpu_cold_pool_->num_threads(), cpu_cold_pool_->num_workers(),
                cpu_cold_isa_name(cpu_cold_pool_->isa()), eligible_layers, n_layers);
        } else {
            std::fprintf(stderr,
                "[moe-cpu-cold] requested (%s) but 0/%d layers are XeBit3/XeBit4 (3b/3b, 3b/4b, 4b/4b) top_k<=%d eligible (top_k=%d); staying on GPU BCS path\n",
                cpu_cold_moe_mode_name(moe_cpu_cold_cfg_.mode), n_layers, kCpuColdMaxTopK, cfg_.top_k);
        }
    }
    std::fprintf(stderr,
        "[moe-cache] K=%d of %d slots/layer x %d layers (policy %s, S=%d slots in %zu class%s, wave %d, float %d): VRAM %.2f GiB (free before %.2f GiB), "
        "pinned host %.2f GiB, %s copy engine; device total %.2f GiB of %.2f GiB\n",
        moe_slots_ / n_layers, E, n_layers, rrip ? "rrip" : (global ? "global" : "per-layer"), moe_slots_, moe_classes_.size(), moe_classes_.size() == 1 ? "" : "es",
        moe_wave_, moe_classes_[0].res->float_slots(), moe_slot_vram_bytes_ / (double)GiB, free_bytes / (double)GiB,
        moe_pinned_bytes_ / (double)GiB, l0_.has_copy_engine() ? "BCS" : "no", l0_.alloc_device_bytes_ / (double)GiB, total / (double)GiB);
    if (moe_tier_) {
        std::fprintf(stderr,
            "[moe-cache] tiers: tier 2 = %d pinned host slots (%.2f GiB, %.2f MiB each) + %d-slot prefill bounce ring; tier 3 = checkpoint reads "
            "via %s I/O (%s), 8 threads; routed experts total %.2f GiB\n",
            moe_tier_->host_slots(), (double)host_slots * slot_bytes / (double)GiB, slot_bytes / 1048576.0, ring_slots,
            moe_io_mode_name(moe_tier_->mode()), moe_tier_->mode_note().c_str(), pinned_store_bytes / (double)GiB);
        const std::string hint = moe_mirror_hint(pinned_store_bytes, moe_opt_.host_share, host_gb, mem_avail);
        if (!hint.empty()) std::fprintf(stderr, "%s\n", hint.c_str());
    } else {
        std::fprintf(stderr, "[moe-cache] tiers: full pinned mirror (%.2f GiB), no tier-3 reads\n", pinned_store_bytes / (double)GiB);
    }
}

// (Re)build the residency classes: one slab per tensor kind and one planner per group of layers. Any previous slabs are
// returned first, so the >4 GiB fallback can rebuild with smaller groups.
void Qwen4Engine::moe_build_classes(const std::vector<std::vector<int>>& groups, const std::vector<int>& slots, bool global, bool rrip) {
    const int E = cfg_.num_experts;
    for (auto& mc : moe_classes_) {
        for (auto& ct : mc.tensors) {
            if (ct.vm_range >= 0) throw std::logic_error("moe_build_classes: an elastic (--moe-kv-lend) slab cannot be rebuilt");
            l0_.free_device(ct.dev, (size_t)mc.S * ct.per_expert);
        }
    }
    moe_classes_.clear();
    moe_slot_vram_bytes_ = 0;
    moe_slots_ = 0;
    moe_classes_.resize(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        auto& mc = moe_classes_[c];
        mc.layers = groups[c];
        mc.S = slots[c];
        const auto& ref0 = moe_tensors_[mc.layers[0]];
        for (const auto& r : ref0) {
            MoeCacheTensor ct;
            ct.per_expert = r.per_expert;
            ct.dev = l0_.alloc_device((size_t)mc.S * r.per_expert, 64);
            mc.tensors.push_back(ct);
            moe_slot_vram_bytes_ += (uint64_t)mc.S * r.per_expert;
        }
        for (size_t i = 0; i < mc.layers.size(); ++i) {
            const int l = mc.layers[i];
            for (size_t t = 0; t < mc.tensors.size(); ++t) *moe_tensors_[l][t].dev = mc.tensors[t].dev;
            layers_[layer_begin_ + l].exp_gate_up.E = mc.S;
            layers_[layer_begin_ + l].exp_down.E = mc.S;
            layers_[layer_begin_ + l].moe_cache_idx = (int)c;
            layers_[layer_begin_ + l].moe_local = (int)i;
            layers_[layer_begin_ + l].moe_layer = l;   // stage-local index: 0 opens a forward call, and keys the tier store
        }
        mc.res = std::make_unique<MoeResidency>((int)mc.layers.size(), E, mc.S, moe_wave_, global, -1, rrip);
        moe_slots_ += mc.S;
    }
}

// --moe-kv-lend: rebuild class 0's slabs as elastic virtual ranges. Slots [0, S) keep fixed pages; slots [S, S_max) map
// unified-KV pool pages while the pool has headroom (moe_kv_lend_grow) and return them before KV needs them
// (moe_kv_lend_reclaim). S_max keeps every tensor slab <= 4 GiB - 64 KiB, the range the AOT kernels address without the
// canary, and never exceeds the class's expert count.
void Qwen4Engine::moe_kv_lend_init() {
    constexpr uint64_t kSlabLimit = (4ULL << 30) - (64ULL << 10);
    if (!kv_unified_ || !l0_.vmem_ready()) {
        throw std::runtime_error("Fail-closed: --moe-kv-lend needs the unified paged KV pool (--kv-unified) on a driver with "
                                 "Level-Zero virtual memory; this engine runs static KV slots");
    }
    if (moe_classes_.size() != 1) {
        throw std::runtime_error("Fail-closed: --moe-kv-lend lends to one residency class; this engine has " + std::to_string(moe_classes_.size()) +
                                 " (layers with different expert shapes, or slabs regrouped below 4 GiB). Drop --moe-kv-lend.");
    }
    auto& mc = moe_classes_[0];
    const int S = mc.S;
    std::vector<uint64_t> pe;
    for (const auto& ct : mc.tensors) pe.push_back(ct.per_expert);
    const int s_max = (int)std::min<int64_t>(moe_lend_slot_cap(pe, kSlabLimit), (int64_t)mc.layers.size() * cfg_.num_experts);
    if (s_max <= S) {
        throw std::runtime_error("Fail-closed: --moe-kv-lend has no room to grow: the expert slab already holds " + std::to_string(S) +
                                 " slots and the elastic limit (every tensor slab <= 4 GiB - 64 KiB, at most every expert of the class) is " +
                                 std::to_string(s_max) + ". Drop --moe-kv-lend.");
    }
    for (auto& ct : mc.tensors) {
        l0_.free_device(ct.dev, (size_t)S * ct.per_expert);
        ct.dev = nullptr;
        ct.vm_range = l0_.vmem_reserve_elastic((size_t)s_max * ct.per_expert, (size_t)S * ct.per_expert, &ct.dev);
    }
    for (const int l : mc.layers) {
        for (size_t t = 0; t < mc.tensors.size(); ++t) *moe_tensors_[l][t].dev = mc.tensors[t].dev;
        layers_[layer_begin_ + l].exp_gate_up.E = s_max;   // slot-id bound of the routed kernels
        layers_[layer_begin_ + l].exp_down.E = s_max;
    }
    mc.S = s_max;
    mc.res = std::make_unique<MoeResidency>((int)mc.layers.size(), cfg_.num_experts, s_max, moe_wave_, moe_global_, -1, moe_rrip_);
    mc.res->set_active_slots(S);
    moe_lend_geom_ = MoeLendGeometry{S, s_max, l0_.vmem_chunk_bytes(), pe};
    uint64_t slot_bytes = 0;
    for (uint64_t b : pe) slot_bytes += b;
    std::fprintf(stderr, "[moe-kv-lend] %d fixed expert slots, up to %d more on free unified-KV pages (%.2f MiB per slot)\n",
                 S, s_max - S, (double)slot_bytes / 1048576.0);
}

// Forward start: lend free pool pages to the expert cache in whole quanta, keeping the reserve free. New slots are unused
// by anything queued, so no drain is needed. A refused map (the pool changed under us) leaves everything as it was.
void Qwen4Engine::moe_kv_lend_grow() {
    if (!moe_lend_) {
        if (slots_.empty()) return;   // the KV pool cap is final once the slot pool exists
        moe_lend_ = std::make_unique<MoeKvLender>(*moe_lend_geom_, moe_kv_lend_reserve_chunks(l0_.vmem_max_chunks()), kMoeKvLendQuantum);
        std::fprintf(stderr, "[moe-kv-lend] pool %zu x %zu MiB pages, reserve %llu pages never lent, quantum %d slots\n",
                     l0_.vmem_max_chunks(), l0_.vmem_chunk_bytes() >> 20, (unsigned long long)moe_lend_->reserve_chunks(), kMoeKvLendQuantum);
    }
    const int target = moe_lend_->grow_target(l0_.vmem_available_chunks());
    if (target <= moe_lend_->lent()) return;
    auto& mc = moe_classes_[0];
    std::vector<L0Runtime::VmemGrow> grows;
    for (const auto& ct : mc.tensors) grows.push_back({ct.vm_range, (size_t)(moe_lend_geom_->s_base + target) * ct.per_expert});
    if (!l0_.vmem_ensure_mapped_all(grows)) return;
    mc.res->set_active_slots(moe_lend_geom_->s_base + target);
    moe_lend_->commit(target);
}

// Before KV maps `need_chunks` pages: give back lent slots until the pool covers the need plus the reserve. Both engines
// drain first, because queued kernels may still read a retired slot and queued copies may still write one.
void Qwen4Engine::moe_kv_lend_reclaim(uint64_t need_chunks) {
    const int target = moe_lend_->reclaim_target(l0_.vmem_available_chunks(), need_chunks);
    if (target >= moe_lend_->lent()) return;
    if (moe_loads_pending_ || moe_deferred_idx_ >= 0) throw std::logic_error("moe_kv_lend_reclaim: expert loads are still being planned");
    l0_.sync();
    l0_.sync_queue();
    if (l0_.has_copy_engine()) l0_.sync_bcs();
    imm_dirty_ = false;
    auto& mc = moe_classes_[0];
    mc.res->set_active_slots(moe_lend_geom_->s_base + target);
    for (size_t t = 0; t < mc.tensors.size(); ++t) {
        l0_.vmem_trim(mc.tensors[t].vm_range, (size_t)moe_lend_geom_->tensor_chunks(t, target));
    }
    moe_lend_->commit(target);
}

// --moe-hot-profile: load the ranking (a missing file starts a new one), fill the VRAM slots hottest-first from the init
// sources, and queue the next ranks into free tier-2 host slots. Tier-3 reads run on the pread pool while the server
// finishes starting; moe_cache_begin_forward waits for them before the first planner call.
void Qwen4Engine::moe_hot_init(const std::vector<std::string>& layer_sigs) {
    const int E = cfg_.num_experts;
    const int n_layers = local_layers();
    const int L0 = layer_begin_;
    const bool stage = L0 != 0 || layer_end_ != cfg_.num_layers;
    moe_hot_path_ = moe_opt_.hot_profile + (stage ? ".layers" + std::to_string(L0) + "-" + std::to_string(layer_end_) : "");
    const uint64_t id = moe_hot_profile_identity(model_dir_, L0, layer_end_, E, cfg_.top_k, layer_sigs);
    std::optional<MoeHotProfile> loaded = MoeHotProfile::load(moe_hot_path_, id, n_layers, E);
    const bool warm = loaded && loaded->pairs() > 0;
    moe_hot_ = std::make_unique<MoeHotProfile>(loaded ? std::move(*loaded) : MoeHotProfile(id, n_layers, E));
    moe_hot_saved_at_ = std::chrono::steady_clock::now();
    if (!warm) {
        std::fprintf(stderr, "[moe-hot] %s: no recorded routing yet; the cache starts cold and the profile is saved on shutdown and every %d s\n",
                     moe_hot_path_.c_str(), kMoeHotSaveSeconds);
        return;
    }
    const std::vector<int32_t> ranked = moe_hot_->ranked_keys();   // stage-local layer * E + expert
    std::vector<std::vector<int32_t>> by_class(moe_classes_.size());
    for (const int32_t k : ranked) {
        const auto& lw = layers_[(size_t)(L0 + k / E)];
        by_class[(size_t)lw.moe_cache_idx].push_back(lw.moe_local * E + k % E);
    }
    std::vector<uint8_t> in_vram((size_t)n_layers * E, 0);
    uint64_t min_clock = 0;
    size_t n_warm = 0;
    for (size_t c = 0; c < moe_classes_.size(); ++c) {
        auto& mc = moe_classes_[c];
        uint64_t mc_clock = 0;
        const std::vector<MoeLoad> loads = mc.res->warm_start(by_class[c], mc_clock);
        min_clock = std::max(min_clock, mc_clock);
        for (const MoeLoad& ld : loads) {
            const int l = mc.layers[(size_t)(ld.key / E)], e = ld.key % E;
            for (size_t t = 0; t < mc.tensors.size(); ++t) {
                const auto& ct = mc.tensors[t];
                l0_.h2d(static_cast<uint8_t*>(ct.dev) + (size_t)ld.slot * ct.per_expert,
                        moe_init_src_[(size_t)l][t] + (size_t)e * ct.per_expert, ct.per_expert);
            }
            in_vram[(size_t)l * E + e] = 1;
            if (++n_warm % 256 == 0) l0_.sync();   // bound the queued copies
        }
    }
    l0_.sync();
    moe_clock_ = moe_clock_cur_ = min_clock;   // every real use stamps newer than the warm entries
    size_t n_staged = 0;
    if (moe_tier_) {
        std::vector<int32_t> rest;
        for (const int32_t k : ranked) if (!in_vram[(size_t)k]) rest.push_back(k);
        n_staged = moe_tier_->start_prestage(rest, moe_prestage_io_);
        moe_prestage_pending_ = n_staged > 0;
    }
    std::fprintf(stderr, "[moe-hot] %s: %llu routed pairs on record; %zu experts warm in VRAM, %zu pre-staging into tier-2 host RAM\n",
                 moe_hot_path_.c_str(), (unsigned long long)moe_hot_->pairs(), n_warm, n_staged);
}

void Qwen4Engine::moe_hot_save(const char* when) noexcept {
    try {
        moe_hot_->save_atomic(moe_hot_path_);
        moe_hot_saved_at_ = std::chrono::steady_clock::now();
    } catch (const std::exception& ex) {
        // Serving does not depend on the file: report the failure and retry at the next save point.
        std::fprintf(stderr, "[moe-hot] WARNING: %s save failed: %s\n", when, ex.what());
    }
}

// Init canary for slabs above 4 GiB - 64 KiB. Per class, the real routed path (router -> shared expert -> routed
// kernels, decode M=1, verify M=8, prefill tile64 M=16 and tile128 M=256) runs twice on one fixed BF16 input: once with
// expert e read from slot e (bottom of the slab), once from slot S-E+e (top of the slab). Slot contents are identical,
// so the outputs must be bit-identical. A mismatch means addressing above 4 GiB is broken for these kernel modules.
bool Qwen4Engine::moe_canary(std::string& why) {
    step_decode_rows_ = q4_step_decode_rows(/*decode_step=*/true, max_decode_batch_);
    const int E = cfg_.num_experts;
    const int H = cfg_.hidden_size;
    constexpr uint64_t kSlabLimit = (4ULL << 30) - (64ULL << 10);
    std::vector<int> Ms = {1, 8};
    if (max_batch_ >= 16) Ms.push_back(16);
    if (max_batch_ >= 256) Ms.push_back(256);
    const int Mmax = Ms.back();
    std::vector<uint16_t> hx((size_t)Mmax * H);
    uint32_t r = 12345u;
    for (auto& v : hx) {   // deterministic BF16 in [-0.5, 0.5)
        r = r * 1664525u + 1013904223u;
        const float f = ((int)(r >> 8) / 16777216.0f - 0.5f);
        uint32_t bits; std::memcpy(&bits, &f, 4);
        v = (uint16_t)(bits >> 16);
    }
    void* d_x = l0_.alloc_device(hx.size() * 2, 64);
    void* d_o = l0_.alloc_device(hx.size() * 2, 64);
    l0_.h2d(d_x, hx.data(), hx.size() * 2);
    l0_.sync();
    bool ok = true;
    char note[256];
    int tested = 0;
    for (size_t c = 0; c < moe_classes_.size() && ok; ++c) {
        auto& mc = moe_classes_[c];
        uint64_t big = 0;
        for (const auto& t : mc.tensors) big = std::max<uint64_t>(big, (uint64_t)mc.S * t.per_expert);
        if (big <= kSlabLimit) continue;
        if (mc.S < 2 * E) { why = "class " + std::to_string(c) + " has fewer than 2*E slots"; return false; }
        const int rep = mc.layers[0];
        const Q4LayerWeights& lw = layers_[layer_begin_ + rep];
        const int bases[2] = {0, mc.S - E};
        // Load all E experts of the representative layer into both windows.
        for (int w = 0; w < 2; ++w) {
            for (size_t t = 0; t < mc.tensors.size(); ++t) {
                const auto& ct = mc.tensors[t];
                for (int e = 0; e < E; ++e) {
                    l0_.h2d(static_cast<uint8_t*>(ct.dev) + (size_t)(bases[w] + e) * ct.per_expert,
                            moe_init_src_[rep][t] + (size_t)e * ct.per_expert, ct.per_expert);
                }
            }
        }
        l0_.sync();
        for (int M : Ms) {
            std::vector<uint8_t> res[2];
            for (int w = 0; w < 2 && ok; ++w) {
                moe_canary_base_ = bases[w];
                try {
                    launch_moe(lw, d_x, d_o, M);
                    l0_.sync();
                    res[w].resize((size_t)M * H * 2);
                    l0_.d2h(res[w].data(), d_o, res[w].size());
                    l0_.sync();
                } catch (const std::exception& ex) {
                    moe_canary_base_ = -1;
                    why = std::string("class ") + std::to_string(c) + " M=" + std::to_string(M) + " window " + std::to_string(w) + " raised: " + ex.what();
                    ok = false;
                }
            }
            moe_canary_base_ = -1;
            if (!ok) break;
            bool nonzero = false;
            for (uint8_t b : res[0]) { if (b) { nonzero = true; break; } }
            if (!nonzero) { why = "class " + std::to_string(c) + " M=" + std::to_string(M) + " produced an all-zero output (vacuous canary)"; ok = false; break; }
            if (res[0] != res[1]) {
                size_t first = 0;
                while (first < res[0].size() && res[0][first] == res[1][first]) ++first;
                why = "class " + std::to_string(c) + " M=" + std::to_string(M) + ": slot window [" + std::to_string(bases[1]) + "," + std::to_string(mc.S) +
                      ") differs from [0," + std::to_string(E) + ") at byte " + std::to_string(first);
                ok = false;
                break;
            }
            ++tested;
        }
    }
    moe_canary_base_ = -1;
    l0_.free_device(d_x, hx.size() * 2);
    l0_.free_device(d_o, hx.size() * 2);
    if (ok) {
        std::snprintf(note, sizeof(note), "%d class/M checks bit-identical between slot windows at the bottom and the top of the slab", tested);
        why = note;
    }
    return ok;
}

// Layer 0 opens a forward call: every layer of the call stamps with the same clock, then the clock advances by M.
void Qwen4Engine::moe_cache_begin_forward(const Q4LayerWeights& lw, int M) {
    if (lw.moe_layer != 0) return;
    if (moe_prestage_pending_) {   // tier 2 already maps the pre-staged slots: their reads must land before any lookup
        moe_prestage_pending_ = false;
        try {
            moe_tier_->finish_io();
        } catch (...) {
            moe_tier_->reset();
            throw;
        }
    }
    if (moe_lend_geom_ && moe_canary_base_ < 0) moe_kv_lend_grow();
    if (moe_hot_ && std::chrono::steady_clock::now() - moe_hot_saved_at_ >= std::chrono::seconds(kMoeHotSaveSeconds)) moe_hot_save("periodic");
    moe_clock_cur_ = moe_clock_;
    moe_clock_ += (uint64_t)M;
}

// Copy event slots: ev_load[w] = copy_event(w) is signalled by the last BCS copy of wave w; ev_done[w] =
// copy_event(kMaxWaves + w) is signalled on the compute list once wave w's kernels finished. Decode uses ev_load(0).
static ze_event_handle_t moe_ev_load(const L0Runtime& l0, int w) { return l0.copy_event((uint32_t)w); }
static ze_event_handle_t moe_ev_done(const L0Runtime& l0, int w) { return l0.copy_event((uint32_t)(MoeResidency::kMaxWaves + w)); }
// Signalled on the compute list once the router ids D2H (and everything before it) finished. Decode overlap order only.
static ze_event_handle_t moe_ev_route(const L0Runtime& l0) { return l0.copy_event((uint32_t)(2 * MoeResidency::kMaxWaves)); }

struct TierDrainGuard {
    MoeTierStore& st;
    explicit TierDrainGuard(MoeTierStore& store) : st(store) {}
    ~TierDrainGuard() noexcept { st.drain_io_noexcept(); }
};

// Queues the copies of one expert load. `signal`, when non-null, is attached to that expert's final tensor copy.
void Qwen4Engine::moe_cache_issue_one_load(MoeClass& mc, const MoeLoad& ld, size_t load_idx, bool via_bcs, bool prefill,
                                           ze_event_handle_t signal, const uint8_t* const* src_tbl) {
    if (moe_tier_ && !src_tbl) throw std::logic_error("moe_cache_issue_one_load: capped host RAM needs tier sources (no full mirror to read)");
    const int E = cfg_.num_experts;
    const size_t T = mc.tensors.size();
    const int local = ld.key / E, e = ld.key % E;
    for (size_t t = 0; t < T; ++t) {
        const auto& ct = mc.tensors[t];
        void* dst = static_cast<uint8_t*>(ct.dev) + (size_t)ld.slot * ct.per_expert;
        const void* src = src_tbl ? src_tbl[load_idx * T + t] : moe_host_[mc.layers[local]][t] + (size_t)e * ct.per_expert;
        ze_event_handle_t sig = (t + 1 == T) ? signal : nullptr;
        if (via_bcs) l0_.h2d_bcs(dst, src, ct.per_expert, sig);
        else l0_.h2d(dst, src, ct.per_expert);
        moe_stats_.bytes_h2d += ct.per_expert;
        ++moe_stats_.copy_cmds;
        if (prefill) moe_stats_.bytes_h2d_pre += ct.per_expert;
    }
}

// Queues the copies of `loads`. via_bcs: on the copy engine, the last copy signals `signal`. Otherwise on the compute list.
void Qwen4Engine::moe_cache_issue_loads(MoeClass& mc, const std::vector<MoeLoad>& loads, bool via_bcs, bool prefill,
                                        ze_event_handle_t signal, const uint8_t* const* src_tbl) {
    if (loads.empty()) return;
    if (moe_tier_ && !src_tbl) throw std::logic_error("moe_cache_issue_loads: capped host RAM needs tier sources (no full mirror to read)");
    for (size_t i = 0; i < loads.size(); ++i) {
        moe_cache_issue_one_load(mc, loads[i], i, via_bcs, prefill, (i + 1 == loads.size()) ? signal : nullptr, src_tbl);
    }
}

// Decode misses: tier-3 NVMe reads run one expert ahead of the copy-engine submits. Tier-2 hits are already valid and
// their BCS copies are issued immediately, so even the first NVMe read overlaps the hit-copy submit/DMA burst.
void Qwen4Engine::moe_cache_issue_decode_loads(MoeClass& mc, const std::vector<MoeLoad>& loads) {
    if (loads.empty()) return;
    const bool via_bcs = l0_.has_copy_engine();
    if (via_bcs) l0_.event_host_reset(moe_ev_load(l0_, 0));
    if (!moe_tier_) {
        moe_cache_issue_loads(mc, loads, via_bcs, false, via_bcs ? moe_ev_load(l0_, 0) : nullptr, nullptr);
        moe_loads_pending_ = via_bcs;
        return;
    }

    const int E = cfg_.num_experts;
    const int local = loads[0].key / E;
    std::vector<int> experts(loads.size());
    for (size_t i = 0; i < loads.size(); ++i) {
        if (loads[i].key / E != local) throw std::runtime_error("Fail-closed: loads of one MoE step span two layers");
        experts[i] = loads[i].key % E;
    }
    const int layer = mc.layers[(size_t)local];
    moe_src_buf_.resize(loads.size() * mc.tensors.size());
    moe_tier_->prepare_decode(layer, experts.data(), (int)experts.size(), moe_src_buf_.data(), moe_io_plan_);
    TierDrainGuard drain_guard{*moe_tier_};

    if (!via_bcs) {
        moe_tier_->run_decode_io(moe_io_plan_, 0, (int)loads.size());
        moe_cache_issue_loads(mc, loads, false, false, nullptr, moe_src_buf_.data());
        return;
    }

    std::vector<int> hits, t3s;
    for (int i = 0; i < (int)loads.size(); ++i) (moe_io_plan_.ready[(size_t)i] ? hits : t3s).push_back(i);
    if (!t3s.empty() && !moe_tier_->start_decode_io(moe_io_plan_, t3s[0], t3s[0] + 1)) {
        throw std::logic_error("moe_cache_issue_decode_loads: first tier-3 expert has no I/O jobs");
    }
    for (size_t h = 0; h < hits.size(); ++h) {
        const int idx = hits[h];
        ze_event_handle_t sig = (t3s.empty() && h + 1 == hits.size()) ? moe_ev_load(l0_, 0) : nullptr;
        moe_cache_issue_one_load(mc, loads[(size_t)idx], (size_t)idx, true, false, sig, moe_src_buf_.data());
    }
    for (size_t k = 0; k < t3s.size(); ++k) {
        moe_tier_->finish_io();   // waits for t3s[k]
        if (k + 1 < t3s.size() && !moe_tier_->start_decode_io(moe_io_plan_, t3s[k + 1], t3s[k + 1] + 1)) {
            throw std::logic_error("moe_cache_issue_decode_loads: next tier-3 expert has no I/O jobs");
        }
        const int idx = t3s[k];
        moe_cache_issue_one_load(mc, loads[(size_t)idx], (size_t)idx, true, false,
                                 (k + 1 == t3s.size()) ? moe_ev_load(l0_, 0) : nullptr, moe_src_buf_.data());
    }
    moe_loads_pending_ = true;
}

// Stages one prefill wave. With a tiered host, tier-2 hits copy immediately; tier-3 misses are read in four-expert
// slices, and slice k+1 reaches NVMe before slice k's BCS copies are submitted.
void Qwen4Engine::moe_cache_stage_prefill_wave(MoeClass& mc, int layer, const std::vector<MoeLoad>& loads, int wave_idx,
                                               int fence, bool via_bcs, const std::vector<uint8_t>& warm_admit,
                                               int last_ring_wave[2]) {
    if (loads.empty()) return;
    if (!moe_tier_) {
        if (via_bcs && fence >= 0) l0_.bcs_wait(moe_ev_done(l0_, fence));
        moe_cache_issue_loads(mc, loads, via_bcs, true, via_bcs ? moe_ev_load(l0_, wave_idx) : nullptr, nullptr);
        return;
    }

    const int E = cfg_.num_experts;
    std::vector<int> experts(loads.size());
    std::vector<uint8_t> admit_w;
    for (size_t i = 0; i < loads.size(); ++i) {
        const int local = loads[i].key / E;
        if (mc.layers[(size_t)local] != layer) throw std::runtime_error("Fail-closed: loads of one MoE prefill wave span two layers");
        experts[i] = loads[i].key % E;
        if (!warm_admit.empty()) admit_w.push_back(warm_admit[(size_t)experts[i]]);
    }
    moe_src_buf_.resize(loads.size() * mc.tensors.size());
    moe_tier_->prepare_prefill(layer, experts.data(), (int)loads.size(), wave_idx & 1, moe_src_buf_.data(), moe_io_plan_,
                               admit_w.empty() ? nullptr : admit_w.data());
    TierDrainGuard drain_guard{*moe_tier_};

    if (!via_bcs) {
        if (moe_io_plan_.uses_ring) {
            if (last_ring_wave[wave_idx & 1] >= 0) l0_.sync();
            last_ring_wave[wave_idx & 1] = wave_idx;
        }
        moe_tier_->run_prefill_io(moe_io_plan_, 0, (int)loads.size());
        moe_cache_issue_loads(mc, loads, false, true, nullptr, moe_src_buf_.data());
        return;
    }

    if (fence >= 0) l0_.bcs_wait(moe_ev_done(l0_, fence));
    std::vector<int> hits, t3s;
    for (int i = 0; i < (int)loads.size(); ++i) (moe_io_plan_.ready[(size_t)i] ? hits : t3s).push_back(i);
    for (size_t h = 0; h < hits.size(); ++h) {
        const int idx = hits[h];
        ze_event_handle_t sig = (t3s.empty() && h + 1 == hits.size()) ? moe_ev_load(l0_, wave_idx) : nullptr;
        moe_cache_issue_one_load(mc, loads[(size_t)idx], (size_t)idx, true, true, sig, moe_src_buf_.data());
    }
    if (t3s.empty()) return;   // every VRAM miss was already a tier-2 hit: no ring wait and no tier-3 I/O

    if (moe_io_plan_.uses_ring) {
        if (last_ring_wave[wave_idx & 1] >= 0) l0_.event_host_sync(moe_ev_load(l0_, last_ring_wave[wave_idx & 1]));
        last_ring_wave[wave_idx & 1] = wave_idx;
    }
    constexpr size_t kPreSlice = 4;
    size_t s1 = std::min(kPreSlice, t3s.size());
    if (!moe_tier_->start_prefill_io(moe_io_plan_, t3s[0], t3s[s1 - 1] + 1)) {
        throw std::logic_error("moe_cache_stage_prefill_wave: first tier-3 slice has no I/O jobs");
    }
    for (size_t s0 = 0; s0 < t3s.size(); s0 += kPreSlice) {
        s1 = std::min(s0 + kPreSlice, t3s.size());
        moe_tier_->finish_io();   // waits for slice [s0, s1)
        if (s1 < t3s.size()) {
            const size_t next_s1 = std::min(s1 + kPreSlice, t3s.size());
            if (!moe_tier_->start_prefill_io(moe_io_plan_, t3s[s1], t3s[next_s1 - 1] + 1)) {
                throw std::logic_error("moe_cache_stage_prefill_wave: next tier-3 slice has no I/O jobs");
            }
        }
        for (size_t k = s0; k < s1; ++k) {
            const int idx = t3s[k];
            moe_cache_issue_one_load(mc, loads[(size_t)idx], (size_t)idx, true, true,
                                     (k + 1 == t3s.size()) ? moe_ev_load(l0_, wave_idx) : nullptr, moe_src_buf_.data());
        }
    }
}

void Qwen4Engine::moe_cpu_cold_release_holds_noexcept() noexcept {
    if (moe_tier_) {
        for (int s : moe_cpu_cold_t2_holds_) {
            try { moe_tier_->release_tier2_hold(s); } catch (...) {}
        }
    }
    moe_cpu_cold_t2_holds_.clear();
}

void Qwen4Engine::moe_cache_rollback_on_error() noexcept {
    moe_route_phase_.reset();
    if (cpu_cold_pool_) cpu_cold_pool_->drain_noexcept();
    moe_cpu_cold_release_holds_noexcept();
    moe_cpu_cold_active_ = false;
    if (moe_tier_) moe_tier_->drain_io_noexcept();
    moe_prestage_pending_ = false;   // the drain ended the pre-staging reads; the tier reset below drops their mappings
    l0_.active_cl_ = l0_.cmdlist_;
    bool drain_failed = false;
    try { l0_.sync(); } catch (...) { drain_failed = true; }
    try { if (l0_.has_copy_engine()) l0_.sync_bcs(); } catch (...) { drain_failed = true; }
    if (drain_failed) {
        fatal_dma_fault_ = true;
        l0_.dma_fault_poisoned_ = true;
        if (cpu_cold_pool_) (void)cpu_cold_pool_.release();
        if (moe_tier_) (void)moe_tier_.release();
        moe_loads_pending_ = false;
        moe_deferred_idx_ = -1;
        try { moe_deferred_loads_.clear(); } catch (...) { fatal_dma_fault_ = true; }
        return;
    }
    for (auto& mc : moe_classes_) {
        try { if (mc.res) mc.res->reset(); } catch (...) {}
    }
    if (moe_cpu_cold_on_) moe_cpu_cold_tracker_.reset();
    try { if (moe_tier_) moe_tier_->reset(); } catch (...) {}
    moe_loads_pending_ = false;
    moe_deferred_idx_ = -1;
    try { moe_deferred_loads_.clear(); } catch (...) { fatal_dma_fault_ = true; }
    try {
        if (d_router_cnt_) l0_.memset_zero(d_router_cnt_, 64);
        if (d_moe_gu_cnt_) l0_.memset_zero(d_moe_gu_cnt_, d_moe_gu_cnt_bytes_);
        if (d_router_cnt_ || d_moe_gu_cnt_) l0_.sync();
    } catch (...) { fatal_dma_fault_ = true; }
}

void Qwen4Engine::recover_step_on_error(bool sync_replay_queue) noexcept {
    invalidate_prefill_prefetch();
    cancel_async_rank_snapshot();
    l0_.abort_record();
    bool queue_drained = true;
    if (sync_replay_queue || transient_cl_ != nullptr) {
        try { l0_.sync_queue(); } catch (...) { fatal_dma_fault_ = true; queue_drained = false; }
    }
    if (transient_cl_ != nullptr) {
        if (queue_drained) {
            try { l0_.destroy_recorded(transient_cl_); } catch (...) { fatal_dma_fault_ = true; }
        } else {
            // Queue drain unconfirmed: retain transient command list rather than destroying in-flight GPU state.
            fatal_dma_fault_ = true;
        }
        transient_cl_ = nullptr;
    }
    pending_cl_ = nullptr;
    pending_graph_ = nullptr;
    if (moe_slots_ > 0) {
        moe_cache_rollback_on_error();
    } else {
        bool sync_ok = true;
        try { l0_.sync(); } catch (...) { fatal_dma_fault_ = true; sync_ok = false; }
        if (sync_ok) {
            try {
                if (d_router_cnt_) l0_.memset_zero(d_router_cnt_, 64);
                if (d_moe_gu_cnt_) l0_.memset_zero(d_moe_gu_cnt_, d_moe_gu_cnt_bytes_);
                if (d_router_cnt_ || d_moe_gu_cnt_) l0_.sync();
            } catch (...) { fatal_dma_fault_ = true; }
        }
    }
    if (fatal_dma_fault_) {
        l0_.dma_fault_poisoned_ = true;
        if (logits_d2h_stage_) {
            (void)logits_d2h_stage_.release();
            logits_d2h_stage_cap_ = 0;
        }
    }
    imm_dirty_ = false;
    topk_ready_ = false;
}

void Qwen4Engine::recover_multi_slot_on_error() noexcept {
    pending_cl_ = nullptr;
    pending_graph_ = nullptr;
    if (transient_cl_) {
        bool q_ok = true;
        try { l0_.sync_queue(); } catch (...) { fatal_dma_fault_ = true; q_ok = false; }
        if (q_ok) {
            try { l0_.destroy_recorded(transient_cl_); } catch (...) {}
        }
        transient_cl_ = nullptr;
    }
    recover_step_on_error(true);
}

void Qwen4Engine::moe_cache_wait_loads() {
    if (!moe_loads_pending_) return;
    try {
        l0_.ccs_wait(moe_ev_load(l0_, 0));
        moe_loads_pending_ = false;
    } catch (...) {
        moe_cache_rollback_on_error();
        throw;
    }
}

void Qwen4Engine::moe_cache_flush_deferred_loads() {
    if (moe_deferred_idx_ < 0) return;
    const int idx = moe_deferred_idx_;
    std::vector<MoeLoad> loads;
    moe_deferred_idx_ = -1;
    loads.swap(moe_deferred_loads_);
    if (loads.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        moe_cache_issue_decode_loads(moe_classes_[(size_t)idx], loads);
    } catch (...) {
        moe_cache_rollback_on_error();
        throw;
    }
    moe_stats_.stage_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Decode / verify (M <= max_decode_batch_): at most 64 distinct experts; the planner pins this step's resident experts
// and picks an unpinned victim for every miss.
void Qwen4Engine::moe_cache_route(const Q4LayerWeights& lw, int M, bool defer_loads, bool cpu_cold) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const int P = M * cfg_.top_k;
    moe_cache_begin_forward(lw, M);
    l0_.d2h(h_topk_ids_, d_topk_ids_, (size_t)P * sizeof(int));
    if (cpu_cold) {
        l0_.d2h(h_cpu_topk_w_, d_topk_w_, (size_t)P * sizeof(float));
        l0_.d2h(h_cpu_x_rot_, d_moe_x_rot_, (size_t)M * (size_t)cfg_.hidden_size * sizeof(uint16_t));
    }
    l0_.sync(); // drains the step so far: the ids are only valid after the router ran
    moe_cache_plan_decode(lw, M, defer_loads, cpu_cold, t0, clk::now());
}

// Overlapped order, part 1: queue the ids D2H and a host-visible event behind it. The in-order compute list signals the
// event once the router, the D2H and every earlier command (previous layer's routed kernels) have finished.
void Qwen4Engine::moe_cache_route_begin(const Q4LayerWeights& lw, int M, bool cpu_cold) {
    if (!moe_route_ev_ok_) throw std::logic_error("moe_cache_route_begin: no copy-engine event pool");
    const int P = M * cfg_.top_k;
    moe_route_phase_.begin();
    moe_cache_begin_forward(lw, M);
    l0_.d2h(h_topk_ids_, d_topk_ids_, (size_t)P * sizeof(int));
    if (cpu_cold) {
        l0_.d2h(h_cpu_topk_w_, d_topk_w_, (size_t)P * sizeof(float));
        l0_.d2h(h_cpu_x_rot_, d_moe_x_rot_, (size_t)M * (size_t)cfg_.hidden_size * sizeof(uint16_t));
    }
    l0_.event_host_reset(moe_ev_route(l0_));   // the previous layer's wait on this event retired before our router ran
    l0_.ccs_barrier_signal(moe_ev_route(l0_));
}

// Overlapped order, part 2 (after the shared expert is queued): wait for the readback event only, then plan.
// The GPU keeps running the shared expert while the host plans and issues the BCS copies. Loads are issued here,
// not deferred: the shared expert is already queued.
void Qwen4Engine::moe_cache_route_finish(const Q4LayerWeights& lw, int M, bool cpu_cold) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    moe_route_phase_.finish();
    l0_.event_host_sync(moe_ev_route(l0_));
    ++moe_stats_.route_overlapped;
    moe_cache_plan_decode(lw, M, /*defer_loads=*/false, cpu_cold, t0, clk::now());
}

// Host planning shared by both orders. Precondition: h_topk_ids_ holds this step's router ids and every earlier
// command (including the previous layer's routed kernels) has finished, so a victim slot is free to overwrite.
void Qwen4Engine::moe_cache_plan_decode(const Q4LayerWeights& lw, int M, bool defer_loads, bool cpu_cold,
                                        std::chrono::steady_clock::time_point t0,
                                        std::chrono::steady_clock::time_point t1) {
    using clk = std::chrono::steady_clock;
    const int P = M * cfg_.top_k;
    const int E = cfg_.num_experts;
    auto& mc = moe_classes_[lw.moe_cache_idx];
    ++moe_stats_.route_syncs;
    // Both orders reach here with this step's ids in h_topk_ids_; the init canary re-runs the routed path on fixed input.
    if (moe_route_dump_.on() && moe_canary_base_ < 0) moe_route_dump_.record((uint32_t)moe_clock_cur_, lw.moe_layer, M, h_topk_ids_);
    if (moe_hot_ && moe_canary_base_ < 0) moe_hot_->record(lw.moe_layer, h_topk_ids_, P);

    MoeDecodePlan plan;
    std::array<uint8_t, MoeDecodePlan::kMaxPairs> skip_pair{};
    bool used_cpu_cold = false;
    try {
    if (moe_canary_base_ >= 0) {   // >4 GiB canary: every expert e is already in slot base + e
        plan.n_pairs = P;
        for (int p = 0; p < P; ++p) {
            if (h_topk_ids_[p] < 0 || h_topk_ids_[p] >= E) throw std::runtime_error("Fail-closed: router produced expert id outside [0, E)");
            plan.slot_ids[p] = moe_canary_base_ + h_topk_ids_[p];
        }
    } else if (cpu_cold && moe_cpu_cold_on_) {
        used_cpu_cold = true;
        if (P > MoeDecodePlan::kMaxPairs) {
            throw std::runtime_error("Fail-closed: CPU cold MoE decode step exceeds kMaxPairs");
        }
        const int layer = lw.moe_layer;
        const auto& lmap = moe_cpu_cold_layers_[(size_t)layer];
        const int T = (int)moe_tensors_[(size_t)layer].size();
        if (T > 8) throw std::logic_error("moe_cache_plan_decode: unexpected MoE tensor count");

        // Deduplicate experts in this step (at most P <= 64) and decide GPU-hit vs CPU-cold vs BCS-promote.
        std::array<int, MoeDecodePlan::kMaxPairs> dist_e{};
        std::array<uint8_t, MoeDecodePlan::kMaxPairs> dist_cpu{};
        std::array<std::array<const uint8_t*, 8>, MoeDecodePlan::kMaxPairs> dist_ptrs{};
        std::array<int, MoeDecodePlan::kMaxPairs> pair_dist{};
        int n_dist = 0;

        for (int p = 0; p < P; ++p) {
            const int e = h_topk_ids_[p];
            if (e < 0 || e >= E) {
                throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) +
                                         " outside [0, " + std::to_string(E) + ")");
            }
            int d = -1;
            for (int k = 0; k < n_dist; ++k) {
                if (dist_e[(size_t)k] == e) { d = k; break; }
            }
            if (d < 0) {
                d = n_dist++;
                dist_e[(size_t)d] = e;
                dist_cpu[(size_t)d] = 0;
                if (mc.res->slot_of(lw.moe_local, e) >= 0) {
                    ++moe_cpu_cold_stats_.vram_hits;
                    moe_cpu_cold_tracker_.clear_expert(layer, e);
                } else {
                    const bool in_ram = (!moe_tier_) || (moe_tier_->host().lookup(layer * E + e) >= 0);
                    if (!in_ram) {
                        // Tier-3 NVMe miss: never offload to CPU; let the standard BCS/Tier-3 path load it.
                        ++moe_cpu_cold_stats_.nvme_misses;
                    } else if (moe_cpu_cold_tracker_.should_offload_to_cpu(layer, e)) {
                        if (moe_tier_) {
                            int hold_slot = -1;
                            if (moe_tier_->try_acquire_tier2(layer, e, dist_ptrs[(size_t)d].data(), hold_slot)) {
                                moe_cpu_cold_t2_holds_.push_back(hold_slot);
                                dist_cpu[(size_t)d] = 1;
                                ++moe_cpu_cold_stats_.vram_evictions_saved;
                            } else {
                                ++moe_cpu_cold_stats_.nvme_misses;
                            }
                        } else {
                            for (int t = 0; t < T; ++t) {
                                dist_ptrs[(size_t)d][(size_t)t] =
                                    moe_host_[(size_t)layer][(size_t)t] + (size_t)e * moe_tensors_[(size_t)layer][(size_t)t].per_expert;
                            }
                            dist_cpu[(size_t)d] = 1;
                            ++moe_cpu_cold_stats_.vram_evictions_saved;
                        }
                    } else {
                        ++moe_cpu_cold_stats_.bcs_promotions;
                    }
                }
            }
            pair_dist[(size_t)p] = d;
        }

        std::array<CpuColdExpertTask, CpuColdMoePool::kMaxPairs> tasks{};
        int n_cold = 0;
        for (int p = 0; p < P; ++p) {
            const int d = pair_dist[(size_t)p];
            if (dist_cpu[(size_t)d]) {
                skip_pair[(size_t)p] = 1;
                const auto& ptrs = dist_ptrs[(size_t)d];
                auto& tk = tasks[(size_t)n_cold++];
                tk.row = p / cfg_.top_k;
                tk.topk_w = h_cpu_topk_w_[p];
                tk.gu_bits = lmap.gu_bits;
                tk.dn_bits = lmap.dn_bits;
                tk.W_gu = reinterpret_cast<const uint32_t*>(ptrs[(size_t)lmap.gu_w]);
                tk.U_gu = reinterpret_cast<const uint16_t*>(ptrs[(size_t)lmap.gu_u]);
                tk.D_gu = reinterpret_cast<const float*>(ptrs[(size_t)lmap.gu_d]);
                tk.Bias_gu = (lmap.gu_b >= 0) ? reinterpret_cast<const float*>(ptrs[(size_t)lmap.gu_b]) : nullptr;
                tk.W_dn = reinterpret_cast<const uint32_t*>(ptrs[(size_t)lmap.dn_w]);
                tk.U_dn = reinterpret_cast<const uint16_t*>(ptrs[(size_t)lmap.dn_u]);
                tk.D_dn = reinterpret_cast<const float*>(ptrs[(size_t)lmap.dn_d]);
                tk.Bias_dn = (lmap.dn_b >= 0) ? reinterpret_cast<const float*>(ptrs[(size_t)lmap.dn_b]) : nullptr;
            }
        }

        plan = mc.res->route_decode_partial(lw.moe_local, h_topk_ids_, skip_pair.data(), P, cfg_.top_k, moe_clock_cur_);
        if (n_cold > 0) {
            moe_cpu_cold_stats_.cpu_evals += (uint64_t)n_cold;
            cpu_cold_pool_->submit_async(h_cpu_x_rot_, tasks.data(), n_cold, lmap.ed_signs,
                                         M, lw.exp_down.K, cfg_.hidden_size, h_cpu_moe_out_);
            moe_cpu_cold_active_ = true;
        }
    } else {
        plan = mc.res->route_decode(lw.moe_local, h_topk_ids_, P, cfg_.top_k, moe_clock_cur_);
    }
    moe_stats_.hits += (uint64_t)(plan.n_distinct - (int)plan.loads.size());
    moe_stats_.misses += plan.loads.size();
    for (int p = 0; p < P; ++p) {
        if (used_cpu_cold && skip_pair[(size_t)p]) {
            if (plan.slot_ids[p] != -1) {
                throw std::runtime_error("Fail-closed: CPU-offloaded MoE pair received non-negative slot id " +
                                         std::to_string(plan.slot_ids[p]));
            }
            h_slot_ids_[p] = -1;
        } else {
            if (plan.slot_ids[p] < 0 || plan.slot_ids[p] >= mc.S) {
                throw std::runtime_error("Fail-closed: MoE decode plan produced invalid slot id " +
                                         std::to_string(plan.slot_ids[p]) + " outside [0, " + std::to_string(mc.S) + ")");
            }
            h_slot_ids_[p] = plan.slot_ids[p];
        }
    }
    if (lw.moe_layer == 0) { ++moe_stats_.dec_steps; moe_stats_.dec_tokens += (uint64_t)M; }

    if (!plan.loads.empty()) {
        if (defer_loads) {
            if (moe_deferred_idx_ >= 0) throw std::logic_error("moe_cache_route: deferred loads already pending");
            moe_deferred_idx_ = lw.moe_cache_idx;
            moe_deferred_loads_ = std::move(plan.loads);
        } else {
            moe_cache_issue_decode_loads(mc, plan.loads);
        }
    }
    l0_.h2d(d_slot_ids_, h_slot_ids_, (size_t)P * sizeof(int));
    } catch (...) {
        moe_cache_rollback_on_error();
        throw;
    }
    const auto t2 = clk::now();
    moe_stats_.route_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    moe_stats_.stage_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
}

void Qwen4Engine::moe_cpu_cold_finish(void* out, int M, int H) {
    if (!moe_cpu_cold_active_) return;
    try {
        cpu_cold_pool_->wait(&moe_cpu_cold_stats_);
        moe_cpu_cold_release_holds_noexcept();
        moe_cpu_cold_active_ = false;
        l0_.h2d(d_cpu_moe_out_, h_cpu_moe_out_, (size_t)M * (size_t)H * sizeof(uint16_t));
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   out, d_cpu_moe_out_, H);
    } catch (...) {
        moe_cache_rollback_on_error();
        throw;
    }
}

// Prefill (M > max_decode_batch_): the planner returns wave 0 = resident hits (no copy) and waves of <= W missing
// experts, misses ordered by last token so the tail of the chunk stays resident for decode. Loads queue on the
// in-order compute list right before their wave's kernels, so no fence is needed here.
void Qwen4Engine::moe_cache_prefill(const Q4LayerWeights& lw, void* x, int M, int I, bool use_t128) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const int E = cfg_.num_experts;
    const int top_k = cfg_.top_k;
    const int P = M * top_k;
    const auto& eg = lw.exp_gate_up;
    const auto& ed = lw.exp_down;
    auto& mc = moe_classes_[lw.moe_cache_idx];
    const int tile_sz = use_t128 ? 128 : 64;
    moe_cache_begin_forward(lw, M);

    l0_.d2h(h_topk_ids_, d_topk_ids_, (size_t)P * sizeof(int));
    l0_.sync();
    if (l0_.has_copy_engine()) l0_.sync_bcs();   // both engines idle: the plan may reuse any slot, the events may be reset
    const auto t1 = clk::now();

    std::vector<int> cnt(E, 0);
    for (int p = 0; p < P; ++p) {
        const int e = h_topk_ids_[p];
        if (e < 0 || e >= E) throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) + " outside [0, " + std::to_string(E) + ")");
        ++cnt[e];
    }
    if (moe_hot_ && moe_canary_base_ < 0) moe_hot_->record(lw.moe_layer, h_topk_ids_, P);
    MoePrefillPlan plan;
    try {
    if (moe_canary_base_ >= 0) {   // >4 GiB canary: one wave, every routed expert e is already in slot base + e
        plan.waves.resize(1);
        for (int e = 0; e < E; ++e) {
            if (cnt[e] == 0) continue;
            plan.waves[0].experts.push_back(e);
            plan.waves[0].slots.push_back(moe_canary_base_ + e);
        }
        plan.n_hits = (int)plan.waves[0].experts.size();
    } else {
        plan = mc.res->plan_prefill(lw.moe_local, h_topk_ids_, P, top_k, moe_clock_cur_);
    }
    moe_stats_.pre_hits += (uint64_t)plan.n_hits;
    moe_stats_.pre_misses += (uint64_t)plan.n_misses;
    ++moe_stats_.pre_chunks;

    static const bool no_t2_prefill_warm = (env_switch("XE_NO_TIER2_PREFILL_WARM", false));
    std::vector<uint8_t> warm_admit;
    if (moe_tier_ != nullptr && !no_t2_prefill_warm) {
        const int fair_cap = std::max(1, moe_tier_->host_slots() / local_layers());
        const int budget = std::min(moe_tier_->free_slots(), std::max(0, fair_cap - moe_tier_->layer_resident(lw.moe_layer)));
        if (budget > 0) {
            struct WarmCand { int e, wave; };
            std::vector<WarmCand> cands;
            for (int w = 1; w < (int)plan.waves.size(); ++w) {
                for (const auto& ld : plan.waves[w].loads) {
                    const int e = ld.key % E;
                    if (moe_tier_->host().lookup(lw.moe_layer * E + e) < 0) cands.push_back({e, w});
                }
            }
            std::sort(cands.begin(), cands.end(), [&](const WarmCand& x, const WarmCand& y) {
                const bool xr = mc.res->resident(lw.moe_local, x.e), yr = mc.res->resident(lw.moe_local, y.e);
                if (xr != yr) return !xr;
                if (cnt[x.e] != cnt[y.e]) return cnt[x.e] > cnt[y.e];
                if (x.wave != y.wave) return x.wave > y.wave;
                return x.e < y.e;
            });
            warm_admit.assign(E, 0);
            const size_t n_admit = std::min<size_t>((size_t)budget, cands.size());
            for (size_t i = 0; i < n_admit; ++i) warm_admit[cands[i].e] = 1;
        }
    }

    // Sorted-row layout: waves in order, experts within a wave in plan order, pairs within an expert in pair order.
    std::vector<int> row_of(E, -1), fill(E, 0);
    moe_waves_.assign(plan.waves.size(), MoeWave{});
    int row = 0, ntiles = 0;
    for (size_t w = 0; w < plan.waves.size(); ++w) {
        auto& wv = moe_waves_[w];
        const auto& pw = plan.waves[w];
        wv.rows0 = row; wv.tiles0 = ntiles; wv.loads = pw.loads; wv.fence = pw.fence;
        for (size_t i = 0; i < pw.experts.size(); ++i) {
            const int e = pw.experts[i];
            row_of[e] = row;
            for (int j = 0; j < cnt[e]; j += tile_sz) {
                if (pw.slots[i] < 0 || pw.slots[i] >= mc.S) throw std::runtime_error("Fail-closed: MoE prefill plan produced invalid slot id " + std::to_string(pw.slots[i]) + " outside [0, " + std::to_string(mc.S) + ")");
                h_moe_tiles_[3 * ntiles + 0] = pw.slots[i];
                h_moe_tiles_[3 * ntiles + 1] = row + j;
                h_moe_tiles_[3 * ntiles + 2] = std::min(tile_sz, cnt[e] - j);
                ++ntiles;
            }
            row += cnt[e];
        }
        wv.rows1 = row; wv.tiles1 = ntiles;
        h_moe_nt_[w] = wv.tiles1 - wv.tiles0;
    }
    for (int p = 0; p < P; ++p) {
        const int e = h_topk_ids_[p];
        h_moe_perm_[row_of[e] + fill[e]++] = p;
    }
    l0_.h2d(d_moe_perm_, h_moe_perm_, (size_t)P * sizeof(int));
    l0_.h2d(d_moe_tiles_, h_moe_tiles_, (size_t)ntiles * 3 * sizeof(int));
    l0_.h2d(d_moe_ntiles_, h_moe_nt_, plan.waves.size() * sizeof(int));

    // x -> INT8 once per layer, then one gather->gu->silu->dn pass per wave.
    l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, (eg.signs ? eg.signs : signs_by_k_.at(eg.K)), d_xi8_, d_sx_, eg.K);
    void* const sgn_d = ed.signs ? ed.signs : signs_by_k_.at(ed.K);
    char* const xi8 = static_cast<char*>(d_moe_xi8_);
    char* const sx8 = static_cast<char*>(d_moe_sx_);
    char* const gu8 = static_cast<char*>(d_exp_gu_);
    ze_kernel_handle_t kmg = moe_tile_kernel(eg, use_t128);
    ze_kernel_handle_t kmd = moe_tile_kernel(ed, use_t128);
    const int I_exp = ed.K;
    const bool fused_w3_gu = moe_w3a8_fused_gu_ok(eg, ed, I_exp, use_t128);
    const int nw = (int)moe_waves_.size();
    const bool via_bcs = l0_.has_copy_engine();
    for (int w = 0; w < nw; ++w) {
        const auto& wv = moe_waves_[w];
        if (w == 0 && !wv.loads.empty()) throw std::runtime_error("Fail-closed: MoE prefill wave 0 must have no loads");
        if (w >= 1 && wv.loads.empty())  throw std::runtime_error("Fail-closed: MoE prefill wave " + std::to_string(w) + " must have loads");
        if (!wv.loads.empty() && wv.rows1 == wv.rows0) throw std::runtime_error("Fail-closed: MoE prefill wave loads experts no row uses");
        if (wv.fence >= w) throw std::runtime_error("Fail-closed: MoE prefill wave fence is not before its wave");
    }
    if (via_bcs) {   // both engines were drained at the top of this call: no queued command refers to these events
        for (int w = 0; w < nw; ++w) { l0_.event_host_reset(moe_ev_load(l0_, w)); l0_.event_host_reset(moe_ev_done(l0_, w)); }
    }
    // BCS(j): wave j's copies. WAR: the copy engine waits until wave `fence` (newest earlier wave that still reads a victim
    // slot) has finished on the compute list. RAW: the last copy signals ev_load[j], which the compute list waits on.
    int last_ring_wave[2] = {-1, -1};
    auto stage = [&](int j) {
        if (j >= nw || moe_waves_[j].loads.empty()) return;
        const auto& wv = moe_waves_[j];
        moe_cache_stage_prefill_wave(mc, lw.moe_layer, wv.loads, j, wv.fence, via_bcs, warm_admit, last_ring_wave);
    };
    auto gather = [&](int j) {   // reads activations only: safe before the wave's experts have landed
        const auto& wv = moe_waves_[j];
        const int rows = wv.rows1 - wv.rows0;
        if (rows == 0) return;
        void* perm_w = static_cast<char*>(d_moe_perm_) + (size_t)wv.rows0 * sizeof(int);
        l0_.launch(k_moe_gather_i8_, (uint32_t)rows, 1, 1, 16, 1, 1,
                   d_xi8_, d_sx_, perm_w, xi8 + (size_t)wv.rows0 * eg.K, sx8 + (size_t)wv.rows0 * sizeof(float), eg.K, top_k);
    };
    auto expert_gemms = [&](int j) {
        const auto& wv = moe_waves_[j];
        const int rows = wv.rows1 - wv.rows0;
        const int nt = wv.tiles1 - wv.tiles0;
        if (rows == 0 || nt == 0) return;
        void* tiles_w = static_cast<char*>(d_moe_tiles_) + (size_t)wv.tiles0 * 3 * sizeof(int);
        void* nt_w    = static_cast<char*>(d_moe_ntiles_) + (size_t)j * sizeof(int);
        if (fused_w3_gu) {
            launch_moe_w3a8_fused_gu(I_exp, (uint32_t)nt,
                                     d_moe_xi8_, d_moe_sx_, eg, sgn_d,
                                     tiles_w, nt_w, d_exp_gu_, d_exp_act_, P);
            l0_.launch(kmd, (uint32_t)(nt * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                       d_exp_gu_, d_exp_act_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_moe_perm_, tiles_w, nt_w, d_exp_out_, P, ed.N, ed.K, ed.E);
        } else {
            l0_.launch(kmg, (uint32_t)(nt * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       (void*)nullptr, tiles_w, nt_w, d_exp_gu_, P, eg.N, eg.K, eg.E);
            l0_.launch(k_moe_silu_actq8_, (uint32_t)rows, 1, 1, (uint32_t)(I / 8), 1, 1,
                       gu8 + (size_t)wv.rows0 * 2 * I * 2, sgn_d, (void*)nullptr,
                       xi8 + (size_t)wv.rows0 * I, sx8 + (size_t)wv.rows0 * sizeof(float), I);
            l0_.launch(kmd, (uint32_t)(nt * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_moe_perm_, tiles_w, nt_w, d_exp_out_, P, ed.N, ed.K, ed.E);
        }
    };
    auto wave_done = [&](int j) {
        if (via_bcs) l0_.ccs_barrier_signal(moe_ev_done(l0_, j));
        if (moe_debug_) { l0_.sync(); l0_.sync_bcs(); }   // serialised control run: the result must not change
    };
    moe_stats_.pre_waves += (uint64_t)nw;
    if (via_bcs) {
        // Queue resident wave 0 first so CCS starts immediately; the copy engine then stays one wave ahead.
        gather(0); expert_gemms(0); wave_done(0);
        stage(1);
        for (int j = 1; j < nw; ++j) {
            gather(j);
            if (!moe_waves_[j].loads.empty()) l0_.ccs_wait(moe_ev_load(l0_, j));
            expert_gemms(j);
            wave_done(j);
            stage(j + 1);
        }
    } else {
        // No copy engine: the copies queue on the in-order compute list right before their wave.
        for (int j = 0; j < nw; ++j) { stage(j); gather(j); expert_gemms(j); wave_done(j); }
    }
    } catch (...) {
        moe_cache_rollback_on_error();
        throw;
    }
    const auto t3 = clk::now();
    moe_stats_.route_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    moe_stats_.stage_ms += std::chrono::duration<double, std::milli>(t3 - t1).count();
}

bool Qwen4Engine::can_layer_major_prefill() const {
    const char* env = std::getenv("XE_NO_LAYER_MAJOR_PREFILL");
    if (env != nullptr && std::string(env) == "1") return false;
    return moe_slots_ > 0 && tp_size_ == 1 && !pp_stage() && !loop_.enabled && !vision_ctx_.active() &&
           dflash_tap_slot_.empty() && !l0_.ts_enabled_;
}

void Qwen4Engine::check_not_poisoned() const {
    if (fatal_dma_fault_ || l0_.dma_fault_poisoned_) throw std::runtime_error("Fail-closed: engine poisoned after unrecoverable GPU DMA drain failure; restart process");
}

int Qwen4Engine::forward_prefill_layer_major(const int* tok_ids, int pos0, int n_tokens, int chunk_size,
                                             int* out_next_token, bool compute_lm_head, float* dump_last_logits,
                                             bool compute_topk, const std::function<bool()>& should_abort,
                                             bool feed_mtp) {
    check_not_poisoned();
    if (!can_layer_major_prefill() || tok_ids == nullptr || n_tokens <= 0) return 0;
    if (pos0 < 0 || pos0 + n_tokens > max_seq_) throw std::runtime_error("Position exceeds max_seq");
    step_decode_rows_ = q4_step_decode_rows(/*decode_step=*/false, max_decode_batch_);
    if (chunk_size <= step_decode_rows_ || chunk_size > max_batch_) return 0;

    std::vector<int> cand_len;
    for (int off = 0; off < n_tokens;) {
        const int len = std::min(chunk_size, n_tokens - off);
        if (len <= step_decode_rows_) break;
        cand_len.push_back(len);
        off += len;
    }
    const int n_cand = (int)cand_len.size();
    if (n_cand < 2) return 0;

    const int H = cfg_.hidden_size;
    const int E = cfg_.num_experts;
    const int top_k = cfg_.top_k;
    const int hc_dim = cfg_.hc_dim();
    const uint64_t hc_b    = (uint64_t)chunk_size * hc_dim * 2;
    const uint64_t blk_b   = (uint64_t)chunk_size * H * 2;
    const uint64_t inj_b   = (uint64_t)chunk_size * cfg_.hc_count * sizeof(float);
    const uint64_t topkw_b = (uint64_t)chunk_size * top_k * sizeof(float);
    const uint64_t shg_b   = (uint64_t)chunk_size * sizeof(float);
    const uint64_t exp_b   = (uint64_t)chunk_size * top_k * H * 2;
    const uint64_t xi8_b   = (uint64_t)chunk_size * H;
    const uint64_t sx_b    = (uint64_t)chunk_size * sizeof(float);
    const uint64_t p_chunk = (uint64_t)chunk_size * top_k;
    auto tiles_cap_for = [&](int sc) -> uint64_t {
        const uint64_t p_sc = (uint64_t)sc * p_chunk;
        return (p_sc / 64 + (uint64_t)E + (uint64_t)sc * 2 + 64) * 3 * sizeof(int);
    };
    // page_state: hc/blk/inj of chunks 1..sc-1 live in pinned host and bounce through one device buffer.
    // xi8/sx/exp_out are single contiguous [P_sc, ...] slabs so every MoE wave runs ONE merged batch
    // across all sc chunks (100% tile128 fill, 1x weight reads, sc-fold fewer kernel launches).
    auto sc_bytes = [&](int sc, bool page_state) -> uint64_t {
        const uint64_t p_sc = (uint64_t)sc * p_chunk;
        const uint64_t state = page_state ? (hc_b + blk_b + inj_b)
                                          : (uint64_t)(sc - 1) * (hc_b + blk_b + inj_b);
        return state +
               (uint64_t)sc * exp_b +
               (uint64_t)(sc - 1) * (topkw_b + shg_b) +
               (uint64_t)sc * (xi8_b + sx_b) +
               (uint64_t)sc * chunk_size * sizeof(int) +       // positions
               p_sc * sizeof(int) +                            // topk ids
               p_sc * sizeof(int) +                            // permutation
               tiles_cap_for(sc) +                             // merged wave tiles
               (uint64_t)(sc * 2 + 80) * sizeof(int);          // merged sub-wave tile counts
    };

    constexpr uint64_t kL0MarginStandalone = 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kL0MarginMoe = 256ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kExtraSlack = 8ULL * 1024ULL * 1024ULL;
    const uint64_t kL0Margin = std::max(
        (moe_slots_ > 0) ? kL0MarginMoe : kL0MarginStandalone,
        vram_reserve_bytes());
    if (l0_.total_vram_bytes_ == 0) return 0; // fail closed: unknown VRAM falls back to chunk-major prefill
    // Estimate one full-model pass of cold expert H2D bytes across all MoE classes.
    // Paging hc/blk/inj synchronously costs 4 * (sc_page - 1) * (hc+blk+inj) * L per group;
    // only enable page_state when that synchronous PCIe traffic is strictly < half the saved async expert H2D.
    uint64_t cold_pass_bytes = 0;
    for (const auto& mc : moe_classes_) {
        const uint64_t total_exp = (uint64_t)mc.layers.size() * (uint64_t)E;
        const uint64_t res_exp = std::min<uint64_t>(total_exp, (uint64_t)std::max(0, mc.S));
        uint64_t per_exp = 0;
        for (const auto& t : mc.tensors) per_exp += t.per_expert;
        cold_pass_bytes += (total_exp - res_exp) * per_exp;
    }

    struct TempDevs {
        L0Runtime& l0;
        bool& fatal_fault;
        std::vector<std::pair<void*, size_t>> ptrs;
        explicit TempDevs(L0Runtime& r, bool& fatal) : l0(r), fatal_fault(fatal) {}
        ~TempDevs() {
            if (fatal_fault) return;
            for (auto it = ptrs.rbegin(); it != ptrs.rend(); ++it) {
                try { l0.free_device(it->first, it->second); } catch (...) {
                    fatal_fault = true;
                    break;
                }
            }
        }
        void* alloc(size_t bytes) {
            void* p = l0.alloc_device(bytes, 64);
            try { ptrs.push_back({p, bytes}); } catch (...) {
                try { l0.free_device(p, bytes); } catch (...) {}
                throw;
            }
            return p;
        }
    };

    struct DmaDrainGuard {
        L0Runtime& l0;
        bool& fatal_fault;
        bool armed = true;
        std::vector<std::unique_ptr<std::vector<int>>*> pinned;
        explicit DmaDrainGuard(L0Runtime& r, bool& fatal) : l0(r), fatal_fault(fatal) {}
        void disarm() noexcept { armed = false; }
        void pin(std::unique_ptr<std::vector<int>>& v) { pinned.push_back(&v); }
        ~DmaDrainGuard() noexcept {
            if (!armed) return;
            bool drain_failed = false;
            try { l0.sync(); } catch (...) { drain_failed = true; }
            try { if (l0.has_copy_engine()) l0.sync_bcs(); } catch (...) { drain_failed = true; }
            if (drain_failed) {
                fatal_fault = true;
                for (auto* p : pinned) {
                    if (p != nullptr && *p) (void)p->release();
                }
            }
        }
    };

    // Process candidate chunks in dynamically sized groups of >= 2. Map demand-paged VMEM KV pages
    // incrementally per group (rather than all pos0 + n_tokens up front) so long 128K-256K prompts
    // keep borrowing unmapped KV reserve for layer-major scratch across every group that still fits.
    int chunk_pos = 0;
    int done = 0;
    while (chunk_pos < n_cand) {
        if (should_abort && should_abort()) break;
        const int rem_cand = n_cand - chunk_pos;
        if (rem_cand < 2) break;
        auto pick_group = [&](int limit) -> std::pair<int, bool> {
            const uint64_t avail = (l0_.total_vram_bytes_ > l0_.alloc_device_bytes_ + kL0Margin + kExtraSlack)
                ? (l0_.total_vram_bytes_ - l0_.alloc_device_bytes_ - kL0Margin - kExtraSlack)
                : 0;
            int sr = 0, sp = 0;
            for (int cand = limit; cand >= 2; --cand) {
                if (sc_bytes(cand, false) <= avail) { sr = cand; break; }
            }
            for (int cand = limit; cand >= 2; --cand) {
                if (sc_bytes(cand, true) <= avail) { sp = cand; break; }
            }
            auto ng = [&](int s) -> int { return s < 2 ? rem_cand : (rem_cand + s - 1) / s; };
            const uint64_t saved = (sp >= 2 && ng(sp) < ng(sr)) ? (uint64_t)(ng(sr) - ng(sp)) : 0;
            const uint64_t page_io = (sp >= 2)
                ? (4ULL * (uint64_t)(sp - 1) * (hc_b + blk_b + inj_b) * (uint64_t)cfg_.num_layers * (uint64_t)ng(sp))
                : 0;
            const bool ps = (sp >= 2) && (saved > 0) && (page_io * 2ULL < saved * cold_pass_bytes);
            return {ps ? sp : sr, ps};
        };
        auto [sc_try, ps_try] = pick_group(rem_cand);
        (void)ps_try;
        if (sc_try < 2) break;
        int P_try = 0;
        for (int c = 0; c < sc_try; ++c) P_try += cand_len[(size_t)chunk_pos + c];
        ensure_slot_kv_capacity(active_slot_, pos0 + done + P_try);
        auto [sc, page_state] = pick_group(sc_try);
        if (sc < 2) break;
        std::vector<int> c_off((size_t)sc), c_len((size_t)sc);
        int P_sc = 0;
        for (int c = 0; c < sc; ++c) {
            c_off[(size_t)c] = P_sc;
            c_len[(size_t)c] = cand_len[(size_t)chunk_pos + c];
            P_sc += c_len[(size_t)c];
        }
        const int sc_tok0 = done;
        const bool finishes_input = (done + P_sc == n_tokens);
        const bool run_lm = compute_lm_head && finishes_input;

        const size_t hc_bytes    = hc_b;
        const size_t blk_bytes   = blk_b;
        const size_t inj_bytes   = inj_b;
        const size_t topkw_bytes = topkw_b;
        const size_t shg_bytes   = shg_b;
        const size_t pos_bytes   = (size_t)P_sc * sizeof(int);
        const size_t ids_bytes   = (size_t)P_sc * top_k * sizeof(int);
        const size_t max_subwaves = (size_t)sc * 2 + 80;
        const size_t tiles_cap   = (size_t)tiles_cap_for(sc);
        const size_t nt_bytes    = max_subwaves * sizeof(int);

        struct HostPages {
            L0Runtime& l0;
            bool& fatal;
            std::vector<void*> ptrs;
            HostPages(L0Runtime& r, bool& f) : l0(r), fatal(f) {}
            ~HostPages() noexcept {
                if (fatal) return;   // DMA drain is unproven: intentionally retain pinned host memory
                bool drain_failed = false;
                try { l0.sync(); } catch (...) { drain_failed = true; }
                try { if (l0.has_copy_engine()) l0.sync_bcs(); } catch (...) { drain_failed = true; }
                if (drain_failed) {   // retain the pages rather than freeing memory an in-flight DMA may still read
                    fatal = true;
                    return;
                }
                for (void* p : ptrs) {
                    try { l0.free_host(p); } catch (...) { fatal = true; break; }
                }
            }
            void* alloc(size_t n) {
                void* p = l0.alloc_host(n, 4096);
                try { ptrs.push_back(p); } catch (...) {
                    try { l0.free_host(p); } catch (...) { fatal = true; }
                    throw;
                }
                return p;
            }
        };
        TempDevs td(l0_, fatal_dma_fault_);
        HostPages hp(l0_, fatal_dma_fault_);
        std::vector<void*> hc_buf((size_t)sc), blk_buf((size_t)sc), inj_buf((size_t)sc), topk_w_buf((size_t)sc),
                           sh_gate_buf((size_t)sc), exp_out_buf((size_t)sc), xi8_buf((size_t)sc), sx_buf((size_t)sc);
        std::vector<void*> host_hc((size_t)sc, nullptr), host_blk((size_t)sc, nullptr), host_inj((size_t)sc, nullptr);
        void* bounce_hc = nullptr;
        void* bounce_blk = nullptr;
        void* bounce_inj = nullptr;
        hc_buf[0] = d_hc_state_; blk_buf[0] = d_blk_out_; inj_buf[0] = d_hc_inj_;
        topk_w_buf[0] = d_topk_w_; sh_gate_buf[0] = d_sh_gate_;
        if (page_state) {
            bounce_hc = td.alloc(hc_bytes);
            bounce_blk = td.alloc(blk_bytes);
            bounce_inj = td.alloc(inj_bytes);
        }
        for (int c = 1; c < sc; ++c) {
            if (page_state) {
                hc_buf[(size_t)c] = bounce_hc;
                blk_buf[(size_t)c] = bounce_blk;
                inj_buf[(size_t)c] = bounce_inj;
                host_hc[(size_t)c] = hp.alloc(hc_bytes);
                host_blk[(size_t)c] = hp.alloc(blk_bytes);
                host_inj[(size_t)c] = hp.alloc(inj_bytes);
            } else {
                hc_buf[(size_t)c] = td.alloc(hc_bytes);
                blk_buf[(size_t)c] = td.alloc(blk_bytes);
                inj_buf[(size_t)c] = td.alloc(inj_bytes);
            }
            topk_w_buf[(size_t)c] = td.alloc(topkw_bytes);
            sh_gate_buf[(size_t)c] = td.alloc(shg_bytes);
        }
        void* d_lm_exp_out = td.alloc((size_t)P_sc * (size_t)top_k * (size_t)H * 2);
        void* d_lm_xi8     = td.alloc((size_t)P_sc * (size_t)H);
        void* d_lm_sx      = td.alloc((size_t)P_sc * sizeof(float));
        for (int c = 0; c < sc; ++c) {
            exp_out_buf[(size_t)c] = static_cast<uint16_t*>(d_lm_exp_out) + (size_t)c_off[(size_t)c] * (size_t)top_k * (size_t)H;
            xi8_buf[(size_t)c]     = static_cast<char*>(d_lm_xi8) + (size_t)c_off[(size_t)c] * (size_t)H;
            sx_buf[(size_t)c]      = static_cast<float*>(d_lm_sx) + (size_t)c_off[(size_t)c];
        }
        void* d_lm_positions_ = td.alloc(pos_bytes);
        void* d_lm_topk_ids_  = td.alloc(ids_bytes);
        void* d_lm_perm_      = td.alloc(ids_bytes);
        void* d_lm_tiles_     = td.alloc(tiles_cap);
        void* d_lm_nt_        = td.alloc(nt_bytes);
        int* h_lm_topk        = static_cast<int*>(hp.alloc(ids_bytes));
        int* h_lm_perm        = static_cast<int*>(hp.alloc(ids_bytes));
        int* h_lm_tiles       = static_cast<int*>(hp.alloc(tiles_cap));
        int* h_lm_nt          = static_cast<int*>(hp.alloc(nt_bytes));

        try {
            auto pos_vec_owner = std::make_unique<std::vector<int>>((size_t)P_sc);
            std::vector<int>& pos_vec = *pos_vec_owner;
            for (int i = 0; i < P_sc; ++i) pos_vec[(size_t)i] = pos0 + sc_tok0 + i;
            {
                DmaDrainGuard dma_guard(l0_, fatal_dma_fault_);
                dma_guard.pin(pos_vec_owner);
                l0_.h2d(d_lm_positions_, pos_vec.data(), pos_bytes);
                l0_.sync();
                dma_guard.disarm();
            }

            // Paged chunks share one device bounce. stage_out finishes the copy before the bounce is reused.
            auto stage_in = [&](int c) {
                if (!page_state || c == 0) return;
                l0_.h2d(bounce_hc, host_hc[(size_t)c], hc_bytes);
                l0_.h2d(bounce_blk, host_blk[(size_t)c], blk_bytes);
                l0_.h2d(bounce_inj, host_inj[(size_t)c], inj_bytes);
                l0_.sync();
            };
            auto stage_out = [&](int c) {
                if (!page_state || c == 0) return;
                l0_.d2h(host_hc[(size_t)c], bounce_hc, hc_bytes);
                l0_.d2h(host_blk[(size_t)c], bounce_blk, blk_bytes);
                l0_.d2h(host_inj[(size_t)c], bounce_inj, inj_bytes);
                l0_.sync();
            };

            bool lm_route_async = l0_.has_copy_engine() && !moe_debug_ && !pending_snap_.active && !lm_route_async_disabled_;
            if (lm_route_async && !lm_route_ev_pool_) {
                if (!l0_.create_host_event_pair(lm_route_ev_pool_, lm_router_ready_ev_, lm_topk_d2h_ev_) ||
                    !l0_.create_host_event_pair(lm_meta_ev_pool_, lm_meta_h2d_ev_, lm_meta_spare_ev_)) {
                    lm_route_async_disabled_ = true;
                    lm_route_async = false;
                }
            }

            std::vector<std::vector<uint16_t>> h_lm_ple_in((size_t)sc);
            for (int c = 0; c < sc; ++c) {
                const int Mc = c_len[(size_t)c];
                gather_host_inputs(&tok_ids[sc_tok0 + c_off[(size_t)c]], pos0 + sc_tok0 + c_off[(size_t)c], Mc, true);
                uint16_t* dst = h_emb_stage_;
                h_lm_ple_in[(size_t)c].assign(h_ple_stage_, h_ple_stage_ + (size_t)Mc * cfg_.ple_embed_dim);
                l0_.h2d(d_emb_in_, dst, (size_t)Mc * H * 2);
                l0_.launch(k_embed_rep4_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)Mc, 1, 256, 1, 1,
                           d_emb_in_, hc_buf[(size_t)c], H);
                l0_.sync();
                stage_out(c);
            }

            auto run_chunk_layer = [&](const Q4LayerWeights& lw, int l, int c) {
                const int Mc = c_len[(size_t)c];
                void* hc_state = hc_buf[(size_t)c];
                void* blk_out  = blk_buf[(size_t)c];
                void* hc_inj   = inj_buf[(size_t)c];
                const int bucket = depth_bucket(pos0 + sc_tok0 + c_off[(size_t)c] + Mc - 1);
                l0_.d2d(d_positions_, static_cast<int*>(d_lm_positions_) + c_off[(size_t)c], (size_t)Mc * sizeof(int));
                const int commit_flag = 1;
                bool has_prev = (l > 0);

                if (l == cfg_.ple_layer_idx && has_prev) {
                    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)Mc, 1, 256, 1, 1,
                               hc_state, blk_out, hc_inj, H);
                    has_prev = false;
                    std::memcpy(h_ple_stage_, h_lm_ple_in[(size_t)c].data(), (size_t)Mc * cfg_.ple_embed_dim * 2);
                    l0_.h2d(d_ple_in_, h_ple_stage_, (size_t)Mc * cfg_.ple_embed_dim * 2);
                    l0_.sync();
                    launch_ple_linear(d_ple_in_, lw.ple_key_proj, d_ple_key_, Mc, cfg_.hc_dim(), cfg_.ple_embed_dim);
                    launch_ple_linear(d_ple_in_, lw.ple_val_proj, d_ple_val_, Mc, H, cfg_.ple_embed_dim);
                    l0_.launch(k_ple_gate_norm_, (uint32_t)(H == 2048 && Mc >= 128 ? 1 : 4), (uint32_t)Mc, 1, 256, 1, 1,
                               d_ple_key_, d_ple_val_, hc_state, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                               d_ple_gv_, d_ple_gvn_, H, cfg_.rms_norm_eps);
                    int commit_only_0 = 0;
                    launch_ple_conv(d_ple_gv_, d_ple_gvn_, lw.ple_conv1d_w, lw.ple_conv_ring, hc_state,
                                    d_positions_, Mc, cfg_.hc_dim(), commit_flag, commit_only_0);
                }

                void* rs = attn_hc_rot_signs(lw, Mc);
                void* attn_xr = launch_hc(lw.attn_hc, hc_state, blk_out, hc_inj, has_prev, d_mixed_, hc_inj, Mc,
                                          false, rs ? d_dense_x_rot_ : nullptr, rs);

                if (lw.is_linear) {
                    int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv;
                    int c_qkv = 2 * Hk * cfg_.gdn_k_head_dim + Hv * cfg_.gdn_v_head_dim;
                    int in_stride = c_qkv + Hv * cfg_.gdn_v_head_dim, z_off = c_qkv;
                    launch_linear(lw.in_proj_qkvz, d_mixed_, d_qkvz_, Mc, attn_xr);
                    launch_lora_gdn_in(lw, d_mixed_, Mc);
                    launch_bf16_linear(d_mixed_, lw.in_proj_ab_w, d_ab_, Mc, ab_stride, H);
                    if (Mc >= 64 && commit_flag && !env_flag_on("XE_NO_WY_GDN") && !env_flag_on("XE_NO_GDN_L2_PIPE")) {
                        launch_gdn_wy_l2_pipe(lw, Mc, Hk, Hv, c_qkv, in_stride, z_off, ab_stride, commit_flag, blk_out);
                    } else {
                        int no_commit = 0;
                        l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv + 2047) / 2048), (uint32_t)((Mc + 15) / 16), 1, 256, 1, 1,
                                   d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_positions_,
                                   Mc, c_qkv, in_stride, no_commit);
                        l0_.launch(k_gdn_conv_commit_, (uint32_t)((c_qkv + 255) / 256), 3u, 1, 256, 1, 1,
                                   d_qkvz_, lw.conv_ring, d_positions_, Mc, c_qkv, in_stride);
                        int write_out = 1;
                        if (Mc >= 64 && !env_flag_on("XE_NO_WY_GDN")) {
                            l0_.launch(k_gdn_prep_qkab_, (uint32_t)((Mc + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                                       d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                                       d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, Mc, Hk, Hv, ab_stride);
                            launch_gdn_wy(lw.S_state, Mc, Hk, Hv, commit_flag);
                        } else if (use_gdn_fast_m8_ && Mc >= 2 && Mc <= 16) {
                            l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                                       d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                                       Mc, Hk, Hv, ab_stride, commit_flag, write_out);
                        } else if (Mc >= 8 && Mc > minv_m_max_) {
                            l0_.launch(k_gdn_prep_qkab_, (uint32_t)((Mc + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                                       d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                                       d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, Mc, Hk, Hv, ab_stride);
                            l0_.launch(k_gdn_step_pipe_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                                       d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_,
                                       lw.S_state, d_gdn_o_, Mc, Hk, Hv, commit_flag, write_out);
                        } else {
                            l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                                       d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                                       Mc, Hk, Hv, ab_stride, commit_flag, write_out);
                        }
                        launch_gdn_output(lw, Mc, z_off, in_stride, Hv, true, blk_out);
                    }
                } else {
                    launch_qsa(lw, d_mixed_, blk_out, Mc, bucket, attn_xr,
                               q4_qsa_chunk_shape(Mc, step_decode_rows_, pos0 + sc_tok0 + c_off[(size_t)c] + Mc - 1,
                                                  (max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio,
                                                  cfg_.qsa_index()));
                }

                void* mrs = mlp_hc_rot_signs(lw, Mc);
                launch_hc(lw.mlp_hc, hc_state, blk_out, hc_inj, true, d_mixed_, hc_inj, Mc, false,
                          mrs ? d_moe_x_rot_ : nullptr, mrs);

                const int I = lw.sh_down.K;
                launch_bf16_linear(d_mixed_, lw.router_w, d_router_logits_, Mc, E + 1, H);
                if (top_k == 8 && E == 256) {
                    l0_.launch(k_router_from_lg_, (uint32_t)Mc, 1, 1, 16, 1, 1,
                               d_router_logits_, d_mixed_, lw.sh_gate_w, d_topk_ids_, topk_w_buf[(size_t)c], sh_gate_buf[(size_t)c], H);
                } else {
                    if (k_router_gen_ == nullptr) {
                        throw std::runtime_error("Fail-closed: layer-major prefill of checkpoint geometry (num_experts != 256 or top_k != 8) requires qwen4_router_topk_from_logits_gen, missing from the loaded kernel pack");
                    }
                    l0_.launch(k_router_gen_, (uint32_t)Mc, 1, 1, 256, 1, 1,
                               d_router_logits_, d_topk_ids_, topk_w_buf[(size_t)c], sh_gate_buf[(size_t)c], E, top_k);
                }
                l0_.d2d(static_cast<int*>(d_lm_topk_ids_) + (size_t)c_off[(size_t)c] * top_k,
                        d_topk_ids_, (size_t)Mc * top_k * sizeof(int));
                if (lm_route_async && c == sc - 1) l0_.ccs_barrier_signal(lm_router_ready_ev_);

                // Quantize d_mixed_ ONCE directly into (xi8_buf[c], sx_buf[c]) and reuse it in sh_gate_up
                // whenever sh_gate_up shares eg0's Had128 signs and K (eliminates 48 redundant FWHT+actq passes/chunk).
                const auto& eg0 = lw.exp_gate_up;
                void* eg_signs = eg0.signs ? eg0.signs : signs_by_k_.at(eg0.K);
                l0_.launch(k_fwht128_actq_, (uint32_t)Mc, 1, 1, 256, 1, 1,
                           d_mixed_, eg_signs, xi8_buf[(size_t)c], sx_buf[(size_t)c], eg0.K);
                const bool sh_has_had = (lw.sh_gate_up.bits == 4 || lw.sh_gate_up.bits == 3 ||
                                         (q4_is_i8_tier(lw.sh_gate_up) && lw.sh_gate_up.had_block == 128));
                void* sh_signs = (sh_has_had && lw.sh_gate_up.K == eg0.K)
                                 ? (lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K))
                                 : nullptr;
                const bool sh_reuse_xi8 = (sh_signs != nullptr && sh_signs == eg_signs && lw.sh_gate_up.K == eg0.K);
                launch_linear(lw.sh_gate_up, d_mixed_, d_sh_gu_, Mc, nullptr, false,
                              sh_reuse_xi8 ? xi8_buf[(size_t)c] : nullptr,
                              sh_reuse_xi8 ? sx_buf[(size_t)c] : nullptr);
                launch_lora_shared_gu(lw, d_mixed_, Mc);
                const bool lm_sh_down_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::SharedDownProj)].active();
                if (!lm_sh_down_lora && q4_is_i8_tier(lw.sh_down) && lw.sh_down.had_block == 128 && (I & 127) == 0 && k_i8_silu_had_) {
                    void* shd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
                    if (i8_tier_uses_w8a8_pre(lw.sh_down, Mc) && I <= 2048 && k_i8_silu_had_actq8_ != nullptr) {
                        l0_.launch(k_i8_silu_had_actq8_, (uint32_t)Mc, 1, 1, (uint32_t)((I / 128) * 16), 1, 1,
                                   d_sh_gu_, shd_signs, d_xi8_, d_sx_, I);
                        launch_linear(lw.sh_down, d_sh_act_, blk_out, Mc, d_xi8_);
                    } else {
                        l0_.launch(k_i8_silu_had_, (uint32_t)(I / 128), (uint32_t)Mc, 1, 16, 1, 1, d_sh_gu_, shd_signs, d_sh_act_, I);
                        launch_linear(lw.sh_down, d_sh_act_, blk_out, Mc, d_sh_act_);
                    }
                } else if (!lm_sh_down_lora && !q4_is_i8_tier(lw.sh_down) && (I & 127) == 0 && I <= 2048 &&
                           !env_flag_on("XE_NO_D1B") && linear_writes_actq8_d_xi8(lw.sh_down, Mc, nullptr, false) &&
                           k_silu_mul_fwht128_actq_ != nullptr) {
                    void* shd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
                    l0_.launch(k_silu_mul_fwht128_actq_, (uint32_t)Mc, 1, 1, (uint32_t)((I / 128) * 16), 1, 1,
                               d_sh_gu_, shd_signs, d_xi8_, d_sx_, I);
                    launch_linear(lw.sh_down, d_sh_act_, blk_out, Mc, nullptr, false, d_xi8_, d_sx_);
                } else {
                    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)Mc, 1, 256, 1, 1, d_sh_gu_, d_sh_act_, I);
                    launch_linear(lw.sh_down, d_sh_act_, blk_out, Mc);
                }
                launch_lora_shared_down(lw, blk_out, Mc);
            };

            for (int l = 0; l < cfg_.num_layers; ++l) {
                if (l > 0 && should_abort && should_abort()) {
                    l0_.sync();
                    if (l0_.has_copy_engine()) l0_.sync_bcs();
                    imm_dirty_ = false;
                    return done;
                }
                const auto& lw = layers_[(size_t)l];
                const int I = lw.sh_down.K;
                if (lm_route_async) {
                    l0_.event_host_reset(lm_router_ready_ev_);
                    l0_.event_host_reset(lm_topk_d2h_ev_);
                }
                for (int c = 0; c < sc; ++c) {
                    stage_in(c);
                    run_chunk_layer(lw, l, c);
                    stage_out(c);
                }
                if (l == cfg_.ple_layer_idx) {
                    h_lm_ple_in.clear();
                    h_lm_ple_in.shrink_to_fit();
                }

                auto& mc = moe_classes_[(size_t)lw.moe_cache_idx];
                moe_cache_begin_forward(lw, P_sc);
                {
                    const auto t_route0 = std::chrono::steady_clock::now();
                    if (lm_route_async) {
                        // The BCS copy depends only on the router barrier queued after the final chunk's top-k D2D.
                        // Using pinned h_lm_topk avoids per-layer driver bounce-pinning of unpinned host vectors.
                        l0_.bcs_wait(lm_router_ready_ev_);
                        l0_.d2h_bcs(h_lm_topk, d_lm_topk_ids_, ids_bytes, lm_topk_d2h_ev_);
                        l0_.event_host_sync(lm_topk_d2h_ev_);
                    } else {
                        l0_.d2h(h_lm_topk, d_lm_topk_ids_, ids_bytes);
                        l0_.sync();
                    }
                    moe_stats_.route_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_route0).count();
                }

                std::vector<int> cnt_tot((size_t)E, 0);
                const int P_pairs = P_sc * top_k;
                for (int p = 0; p < P_pairs; ++p) {
                    const int e = h_lm_topk[p];
                    if (e < 0 || e >= E) throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) + " outside [0, " + std::to_string(E) + ")");
                    ++cnt_tot[(size_t)e];
                }
                if (moe_hot_ && moe_canary_base_ < 0) moe_hot_->record(lw.moe_layer, h_lm_topk, P_pairs);

                try {
                    MoePrefillPlan plan;
                    if (moe_canary_base_ >= 0) {
                        plan.waves.resize(1);
                        for (int e = 0; e < E; ++e) {
                            if (cnt_tot[(size_t)e] == 0) continue;
                            plan.waves[0].experts.push_back(e);
                            plan.waves[0].slots.push_back(moe_canary_base_ + e);
                        }
                        plan.n_hits = (int)plan.waves[0].experts.size();
                    } else {
                        plan = mc.res->plan_prefill(lw.moe_local, h_lm_topk, P_pairs, top_k, moe_clock_cur_);
                    }
                    moe_stats_.pre_hits += (uint64_t)plan.n_hits;
                    moe_stats_.pre_misses += (uint64_t)plan.n_misses;
                    ++moe_stats_.pre_chunks;
                    moe_stats_.pre_waves += (uint64_t)plan.waves.size();

                    static const bool no_t2_prefill_warm = (env_switch("XE_NO_TIER2_PREFILL_WARM", false));
                    std::vector<uint8_t> warm_admit;
                    if (moe_tier_ != nullptr && !no_t2_prefill_warm) {
                        const int fair_cap = std::max(1, moe_tier_->host_slots() / local_layers());
                        const int budget = std::min(moe_tier_->free_slots(), std::max(0, fair_cap - moe_tier_->layer_resident(lw.moe_layer)));
                        if (budget > 0) {
                            struct WarmCand { int e, wave; };
                            std::vector<WarmCand> cands;
                            for (int w = 1; w < (int)plan.waves.size(); ++w) {
                                for (const auto& ld : plan.waves[(size_t)w].loads) {
                                    const int e = ld.key % E;
                                    if (moe_tier_->host().lookup(lw.moe_layer * E + e) < 0) cands.push_back({e, w});
                                }
                            }
                            std::sort(cands.begin(), cands.end(), [&](const WarmCand& x, const WarmCand& y) {
                                const bool xr = mc.res->resident(lw.moe_local, x.e), yr = mc.res->resident(lw.moe_local, y.e);
                                if (xr != yr) return !xr;
                                if (cnt_tot[(size_t)x.e] != cnt_tot[(size_t)y.e]) return cnt_tot[(size_t)x.e] > cnt_tot[(size_t)y.e];
                                if (x.wave != y.wave) return x.wave > y.wave;
                                return x.e < y.e;
                            });
                            warm_admit.assign((size_t)E, 0);
                            const size_t n_admit = std::min<size_t>((size_t)budget, cands.size());
                            for (size_t i = 0; i < n_admit; ++i) warm_admit[(size_t)cands[i].e] = 1;
                        }
                    }

                    const int nw = (int)plan.waves.size();
                    struct SCWave { std::vector<MoeLoad> loads; int fence = -1; int sw0 = 0; int sw1 = 0; };
                    struct SubWave { int row0 = 0; int rows = 0; int tile0 = 0; int ntiles = 0; };
                    std::vector<SCWave> waves((size_t)nw);
                    for (int w = 0; w < nw; ++w) {
                        waves[(size_t)w].loads = plan.waves[(size_t)w].loads;
                        waves[(size_t)w].fence = plan.waves[(size_t)w].fence;
                        if (w == 0 && !waves[(size_t)w].loads.empty()) throw std::runtime_error("Fail-closed: MoE prefill wave 0 must have no loads");
                        if (w >= 1 && waves[(size_t)w].loads.empty()) throw std::runtime_error("Fail-closed: MoE prefill wave " + std::to_string(w) + " must have loads");
                        if (waves[(size_t)w].fence >= w) throw std::runtime_error("Fail-closed: MoE prefill wave fence is not before its wave");
                    }

                    const auto& eg = lw.exp_gate_up;
                    const auto& ed = lw.exp_down;
                    const bool use_t128 = (P_sc >= 256 && moe_tile_kernel(eg, true) != nullptr && moe_tile_kernel(ed, true) != nullptr);
                    const int tile_sz = use_t128 ? 128 : 64;
                    const int max_sub_rows = chunk_size * top_k;

                    auto perm_all_owner = std::make_unique<std::vector<int>>((size_t)P_pairs, 0);
                    auto tiles_all_owner = std::make_unique<std::vector<int>>();
                    auto nt_all_owner = std::make_unique<std::vector<int>>(max_subwaves, 0);
                    std::vector<int>& perm_all = *perm_all_owner;
                    std::vector<int>& tiles_all = *tiles_all_owner;
                    std::vector<int>& nt_all = *nt_all_owner;
                    tiles_all.reserve(tiles_cap / sizeof(int));

                    std::vector<SubWave> subwaves;
                    subwaves.reserve(max_subwaves);
                    std::vector<int> row_of((size_t)E, -1), fill((size_t)E, 0);
                    int row = 0;
                    for (int w = 0; w < nw; ++w) {
                        const auto& pw = plan.waves[(size_t)w];
                        waves[(size_t)w].sw0 = (int)subwaves.size();
                        SubWave cur{row, 0, (int)tiles_all.size() / 3, 0};
                        auto flush_sw = [&]() {
                            if (cur.rows <= 0) return;
                            const size_t sw_idx = subwaves.size();
                            if (sw_idx >= max_subwaves) throw std::runtime_error("Fail-closed: layer-major MoE sub-wave count exceeds allocation");
                            nt_all[sw_idx] = cur.ntiles;
                            subwaves.push_back(cur);
                            cur = SubWave{cur.row0 + cur.rows, 0, (int)tiles_all.size() / 3, 0};
                        };
                        for (size_t ie = 0; ie < pw.experts.size(); ++ie) {
                            const int e = pw.experts[ie];
                            const int cnt = cnt_tot[(size_t)e];
                            if (cnt == 0) continue;
                            const int slot = pw.slots[ie];
                            if (slot < 0 || slot >= mc.S) throw std::runtime_error("Fail-closed: MoE prefill plan produced invalid slot id " + std::to_string(slot) + " outside [0, " + std::to_string(mc.S) + ")");
                            row_of[(size_t)e] = row;
                            if (cur.rows > 0 && cur.rows + cnt > max_sub_rows && cnt <= max_sub_rows) {
                                flush_sw();
                            }
                            int rem = cnt;
                            while (rem > 0) {
                                if (cur.rows >= max_sub_rows) flush_sw();
                                const int take = std::min(rem, max_sub_rows - cur.rows);
                                for (int j = 0; j < take; j += tile_sz) {
                                    tiles_all.push_back(slot);
                                    tiles_all.push_back(cur.rows + j);
                                    tiles_all.push_back(std::min(tile_sz, take - j));
                                    ++cur.ntiles;
                                }
                                cur.rows += take;
                                rem -= take;
                            }
                            row += cnt;
                        }
                        flush_sw();
                        waves[(size_t)w].sw1 = (int)subwaves.size();
                    }
                    for (int p = 0; p < P_pairs; ++p) {
                        const int e = h_lm_topk[p];
                        const int dst = row_of[(size_t)e] + fill[(size_t)e]++;
                        if (row_of[(size_t)e] < 0 || dst < 0 || dst >= P_pairs) throw std::runtime_error("Fail-closed: layer-major MoE permutation row out of range");
                        perm_all[(size_t)dst] = p;
                    }

                    const size_t tiles_bytes = tiles_all.size() * sizeof(int);
                    if (tiles_bytes > tiles_cap) throw std::runtime_error("Fail-closed: layer-major MoE tile metadata exceeds its allocation");
                    const size_t active_nt_bytes = std::max<size_t>(1, subwaves.size()) * sizeof(int);
                    if (lm_route_async) {
                        // The pinned staging pages are written only after this layer's router D2H completed. That D2H
                        // was queued behind the previous layer's metadata copies on the in-order BCS list, so those
                        // copies are known complete before the pages are reused. CCS waits on the final copy instead
                        // of draining the whole compute queue for three small metadata uploads.
                        std::memcpy(h_lm_perm, perm_all.data(), ids_bytes);
                        if (tiles_bytes > 0) std::memcpy(h_lm_tiles, tiles_all.data(), tiles_bytes);
                        std::memcpy(h_lm_nt, nt_all.data(), active_nt_bytes);
                        l0_.event_host_reset(lm_meta_h2d_ev_);
                        l0_.h2d_bcs(d_lm_perm_, h_lm_perm, ids_bytes, nullptr);
                        if (tiles_bytes > 0) l0_.h2d_bcs(d_lm_tiles_, h_lm_tiles, tiles_bytes, nullptr);
                        l0_.h2d_bcs(d_lm_nt_, h_lm_nt, active_nt_bytes, lm_meta_h2d_ev_);
                        l0_.ccs_wait(lm_meta_h2d_ev_);
                    } else {
                        DmaDrainGuard dma_guard(l0_, fatal_dma_fault_);
                        dma_guard.pin(perm_all_owner);
                        dma_guard.pin(tiles_all_owner);
                        dma_guard.pin(nt_all_owner);
                        l0_.h2d(d_lm_perm_, perm_all.data(), ids_bytes);
                        if (tiles_bytes > 0) l0_.h2d(d_lm_tiles_, tiles_all.data(), tiles_bytes);
                        l0_.h2d(d_lm_nt_, nt_all.data(), active_nt_bytes);
                        l0_.sync();
                        dma_guard.disarm();
                    }

                    const bool via_bcs = l0_.has_copy_engine();
                    if (via_bcs) {
                        for (int w = 0; w < nw; ++w) { l0_.event_host_reset(moe_ev_load(l0_, w)); l0_.event_host_reset(moe_ev_done(l0_, w)); }
                    }
                    int last_ring_wave[2] = {-1, -1};
                    auto stage = [&](int j) {
                        if (j >= nw || waves[(size_t)j].loads.empty()) return;
                        const auto& wv = waves[(size_t)j];
                        moe_cache_stage_prefill_wave(mc, lw.moe_layer, wv.loads, j, wv.fence, via_bcs, warm_admit, last_ring_wave);
                    };
                    ze_kernel_handle_t kmg = moe_tile_kernel(eg, use_t128);
                    ze_kernel_handle_t kmd = moe_tile_kernel(ed, use_t128);
                    const int I_exp = ed.K;
                    const bool fused_w3_gu = moe_w3a8_fused_gu_ok(eg, ed, I_exp, use_t128);
                    void* sgn_d = ed.signs ? ed.signs : signs_by_k_.at(ed.K);
                    auto gather_sw = [&](int sw_idx) {
                        const auto& sw = subwaves[(size_t)sw_idx];
                        if (sw.rows <= 0) return;
                        void* perm_w = static_cast<char*>(d_lm_perm_) + (size_t)sw.row0 * sizeof(int);
                        l0_.launch(k_moe_gather_i8_, (uint32_t)sw.rows, 1, 1, 16, 1, 1,
                                   d_lm_xi8, d_lm_sx, perm_w, d_moe_xi8_, d_moe_sx_, eg.K, top_k);
                    };
                    auto expert_gemms_sw = [&](int sw_idx) {
                        const auto& sw = subwaves[(size_t)sw_idx];
                        if (sw.rows <= 0 || sw.ntiles <= 0) return;
                        void* perm_w  = static_cast<char*>(d_lm_perm_)  + (size_t)sw.row0 * sizeof(int);
                        void* tiles_w = static_cast<char*>(d_lm_tiles_) + (size_t)sw.tile0 * 3 * sizeof(int);
                        void* nt_w    = static_cast<char*>(d_lm_nt_)    + (size_t)sw_idx * sizeof(int);
                        if (fused_w3_gu) {
                            launch_moe_w3a8_fused_gu(I_exp, (uint32_t)sw.ntiles,
                                                     d_moe_xi8_, d_moe_sx_, eg, sgn_d,
                                                     tiles_w, nt_w, d_exp_gu_, d_exp_act_, sw.rows);
                            l0_.launch(kmd, (uint32_t)(sw.ntiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                                       d_exp_gu_, d_exp_act_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                                       perm_w, tiles_w, nt_w, d_lm_exp_out, sw.rows, ed.N, ed.K, ed.E);
                        } else {
                            l0_.launch(kmg, (uint32_t)(sw.ntiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                                       d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                                       (void*)nullptr, tiles_w, nt_w, d_exp_gu_, sw.rows, eg.N, eg.K, eg.E);
                            l0_.launch(k_moe_silu_actq8_, (uint32_t)sw.rows, 1, 1, (uint32_t)(I / 8), 1, 1,
                                       d_exp_gu_, sgn_d, (void*)nullptr, d_moe_xi8_, d_moe_sx_, I);
                            l0_.launch(kmd, (uint32_t)(sw.ntiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                                       d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                                       perm_w, tiles_w, nt_w, d_lm_exp_out, sw.rows, ed.N, ed.K, ed.E);
                        }
                    };
                    auto wave_done = [&](int j) {
                        if (via_bcs) l0_.ccs_barrier_signal(moe_ev_done(l0_, j));
                        if (moe_debug_) { l0_.sync(); l0_.sync_bcs(); }
                    };
                    if (via_bcs) {
                        // Pre-stage all fence-free waves (typically waves 1 & 2 into the 64-slot ping-pong ring)
                        // immediately so BCS runs back-to-back during wave 0's resident-VRAM compute.
                        int next_stage = 1;
                        while (next_stage < nw && waves[(size_t)next_stage].fence < 0) stage(next_stage++);
                        for (int sw_i = waves[0].sw0; sw_i < waves[0].sw1; ++sw_i) {
                            gather_sw(sw_i);
                            expert_gemms_sw(sw_i);
                        }
                        wave_done(0);
                        while (next_stage < nw && waves[(size_t)next_stage].fence <= 0) stage(next_stage++);
                        for (int j = 1; j < nw; ++j) {
                            const int sw0 = waves[(size_t)j].sw0;
                            const int sw1 = waves[(size_t)j].sw1;
                            if (sw0 < sw1) gather_sw(sw0);
                            if (!waves[(size_t)j].loads.empty()) l0_.ccs_wait(moe_ev_load(l0_, j));
                            if (sw0 < sw1) expert_gemms_sw(sw0);
                            for (int sw_i = sw0 + 1; sw_i < sw1; ++sw_i) {
                                gather_sw(sw_i);
                                expert_gemms_sw(sw_i);
                            }
                            wave_done(j);
                            while (next_stage < nw && waves[(size_t)next_stage].fence <= j) stage(next_stage++);
                        }
                    } else {
                        for (int j = 0; j < nw; ++j) {
                            stage(j);
                            for (int sw_i = waves[(size_t)j].sw0; sw_i < waves[(size_t)j].sw1; ++sw_i) {
                                gather_sw(sw_i);
                                expert_gemms_sw(sw_i);
                            }
                            wave_done(j);
                        }
                    }
                } catch (...) {
                    moe_cache_rollback_on_error();
                    throw;
                }

                for (int c = 0; c < sc; ++c) {
                    const int Mc = c_len[(size_t)c];
                    stage_in(c);
                    l0_.launch(k_moe_red_sh_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)Mc, 1, 256, 1, 1,
                               exp_out_buf[(size_t)c], topk_w_buf[(size_t)c], blk_buf[(size_t)c], sh_gate_buf[(size_t)c], d_sh_out_, H, cfg_.top_k);
                    l0_.d2d(blk_buf[(size_t)c], d_sh_out_, (size_t)Mc * H * 2);
                    stage_out(c);
                }
            }

            if (feed_mtp && cfg_.has_mtp && tp_rank_ == 0) {
                // Feed the MTP layer chunk-by-chunk from the completed layer-39 hidden states (#49).
                // Chunk 0 aliases d_hc_state_/d_blk_out_/d_hc_inj_ and is consumed first; chunks >= 1
                // live in TempDevs (disjoint from mtp_forward scratch).
                std::vector<int> c_pos((size_t)chunk_size);
                for (int c = 0; c < sc; ++c) {
                    const int Mc = c_len[(size_t)c];
                    stage_in(c);
                    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)Mc, 1, 256, 1, 1,
                               hc_buf[(size_t)c], blk_buf[(size_t)c], inj_buf[(size_t)c], H);
                    if (c > 0) {
                        l0_.d2d(d_hc_state_, hc_buf[(size_t)c], (size_t)Mc * (size_t)hc_dim * 2);
                    }
                    const int c_p0 = pos0 + sc_tok0 + c_off[(size_t)c];
                    for (int i = 0; i < Mc; ++i) c_pos[(size_t)i] = c_p0 + i;
                    mtp_forward(tok_ids + sc_tok0 + c_off[(size_t)c] + 1, c_pos.data(), Mc,
                                /*from_target_h=*/true, nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
                }
            }
            if (run_lm) {
                const int c = sc - 1;
                const int M_last = c_len[(size_t)c];
                stage_in(c);
                l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M_last, 1, 256, 1, 1,
                           hc_buf[(size_t)c], blk_buf[(size_t)c], inj_buf[(size_t)c], H);
                void* src_hc = static_cast<uint16_t*>(hc_buf[(size_t)c]) + (size_t)(M_last - 1) * cfg_.hc_dim();
                launch_hc(final_mixer_, src_hc, nullptr, nullptr, false, d_mixed_, nullptr, 1);
                enqueue_lm_head(d_mixed_, 1, false, compute_topk);
                l0_.d2h(h_out_tok_, d_out_tok_, sizeof(int));
                if (dump_last_logits != nullptr) {
                    l0_.d2h(ensure_logits_d2h_stage((size_t)cfg_.vocab_size), d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
                }
            }
            l0_.sync();
            imm_dirty_ = false;
            topk_ready_ = run_lm && compute_topk;
            if (run_lm && dump_last_logits != nullptr) {
                std::memcpy(dump_last_logits, logits_d2h_stage_.get(), (size_t)cfg_.vocab_size * sizeof(float));
            }
            if (run_lm && out_next_token) *out_next_token = h_out_tok_[0];
        } catch (...) {
            recover_step_on_error(false);
            throw;
        }

        done += P_sc;
        chunk_pos += sc;
    }
    return done;
}


void Qwen4Engine::enqueue_lm_head(void* h_final, int M, bool use_shadow_draft, bool compute_topk) {
    if (M < 1 || M > max_decode_batch_) {
        throw std::runtime_error("Fail-closed: enqueue_lm_head M=" + std::to_string(M) +
                                 " outside 1.." + std::to_string(max_decode_batch_));
    }
    int eff_V = (use_shadow_draft && has_shadow_lm_head_ && M == 1) ? lm_head_draft_.N : vocab_local_;
    if (tp_size_ > 1 && !use_shadow_draft) compute_topk = true;
    if (use_shadow_draft && has_shadow_lm_head_ && M == 1) {
        eff_V = lm_head_draft_.N; // Slim 65,536 (or full 248,320) lossless XeBit4 shadow draft head!
        launch_linear(lm_head_draft_, h_final, d_draft_logits_bf16_, 1);
        l0_.launch(k_bf16_to_f32_, (uint32_t)((eff_V + 255) / 256), 1, 1, 256, 1, 1,
                   d_draft_logits_bf16_, d_logits_, eff_V);
        const int argmax_wg = argmax_stage1_groups(eff_V);
        l0_.launch(k_argmax_s1_, (uint32_t)argmax_wg, 1u, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, eff_V, argmax_wg);
        l0_.launch(k_argmax_s2_, 1u, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, argmax_wg);
    } else if (use_int8_lmh_) {
        uint32_t nwg = (uint32_t)((eff_V + 127) / 128);
        const int H = cfg_.hidden_size;
        if (k_ms_lmh_row_ && M > 8 && M <= kMsRows && !env_flag_on("XE_LEGACY_W8A8_LMH")) {
            l0_.launch(k_ms_lmh_row_, nwg, (uint32_t)((M + 7) / 8), 1, 128, 1, 1,
                       h_final, lm_head_i8_w_, lm_head_i8_sc_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                       M, eff_V, H);
        } else if (k_i8_lmh_row_ && !env_flag_on("XE_LEGACY_W8A8_LMH")) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int rm = std::min(8, M - r0);
                void* x_r  = static_cast<uint16_t*>(h_final) + (size_t)r0 * H;
                void* lg_r = static_cast<float*>(d_logits_) + (size_t)r0 * eff_V;
                void* mv_r = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * nwg;
                void* mi_r = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * nwg;
                l0_.launch(k_i8_lmh_row_, nwg, 1, 1, 128, 1, 1,
                           x_r, lm_head_i8_w_, lm_head_i8_sc_, lg_r, mv_r, mi_r,
                           rm, eff_V, H);
            }
        } else {
            l0_.launch(k_lm_head_actq8_, (uint32_t)M, 1, 1, 256, 1, 1,
                       h_final, d_lm_xi8_, d_lm_sx_, H);
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int rm = std::min(8, M - r0);
                void* xi_r = static_cast<int8_t*>(d_lm_xi8_) + (size_t)r0 * H;
                void* sx_r = static_cast<float*>(d_lm_sx_) + r0;
                void* lg_r = static_cast<float*>(d_logits_) + (size_t)r0 * eff_V;
                void* mv_r = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * nwg;
                void* mi_r = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * nwg;
                l0_.launch(k_lm_head_i8_vnni_, nwg, 1, 1, 128, 1, 1,
                           xi_r, sx_r, lm_head_i8_w_, lm_head_i8_sc_, lg_r, mv_r, mi_r,
                           rm, eff_V, H);
            }
        }
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, (int)nwg);
    } else if (M <= 8) {
        float softcap = 0.0f;
        uint32_t nwg = (uint32_t)((eff_V + 7) / 8);
        l0_.launch(k_lm_head_gemv_, nwg, 1, 1, 128, 1, 1,
                   h_final, lm_head_bf16_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                   M, eff_V, cfg_.hidden_size, softcap);
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, (int)nwg);
    } else {
        float softcap = 0.0f;
        uint32_t gx = (uint32_t)((eff_V + 127) / 128);
        uint32_t gy = (uint32_t)((M + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx, gy, 1, 64, 1, 1,
                   h_final, lm_head_bf16_, d_logits_, M, eff_V, cfg_.hidden_size, softcap);
        const int argmax_wg = argmax_stage1_groups(eff_V);
        l0_.launch(k_argmax_s1_, (uint32_t)argmax_wg, (uint32_t)M, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, eff_V, argmax_wg);
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, argmax_wg);
    }
    if (lm_lora_rank_ > 0 && !(use_shadow_draft && has_shadow_lm_head_ && M == 1)) {
        launch_lora_lm_head_delta(h_final, M, eff_V);
    }
    if (compute_topk) {
        // qwen4_topk64_s1 lists 2048-logit chunks; d_topk_part_* hold 128 chunk lists per row.
        const int n_chunks = (eff_V + 2047) / 2048;
        if (n_chunks > 128) {
            throw std::runtime_error("Fail-closed: qwen4_topk64 covers 128 x 2048 logits, eff_V=" + std::to_string(eff_V));
        }
        if (topk_fast_) {
            l0_.launch(k_topk64_s1_fast_, (uint32_t)((n_chunks + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_, eff_V, n_chunks);
            l0_.launch(k_topk64_s2_fast_, 1u, (uint32_t)M, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_, d_logits_,
                       d_topk_val_, d_topk_idx_, eff_V, n_chunks, 64);
        } else {
            l0_.launch(k_topk64_s1_, (uint32_t)((n_chunks + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, eff_V, n_chunks);
            l0_.launch(k_topk64_s2_, 1u, (uint32_t)M, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, n_chunks, 64);
        }
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
    }
}

// lm_head LoRA (--lora with an lm_head pair). The base head already wrote FP32 logits into d_logits_ and a fused
// per-workgroup argmax that no longer matches them, so the delta is added to the logits and the argmax is
// recomputed (argmax_f32_stage1 + argmax_reduce_stage2, M rows). h_final is the same BF16 hidden the base head read.
void Qwen4Engine::launch_lora_lm_head_delta(const void* h_final, int M, int eff_V) {
    if (lm_lora_rank_ < 1 || lm_lora_a_ == nullptr || lm_lora_bt_ == nullptr || k_lora_lmh_add_ == nullptr ||
        d_lora_h_ == nullptr || eff_V != vocab_local_) {
        throw std::runtime_error("Fail-closed: corrupt runtime lm_head LoRA state");
    }
    l0_.launch(k_lora_a_proj_, (uint32_t)lm_lora_rank_, (uint32_t)M, 1, 16, 1, 1,
               h_final, lm_lora_a_, d_lora_h_, M, cfg_.hidden_size, lm_lora_rank_);
    l0_.launch(k_lora_lmh_add_, (uint32_t)((eff_V + 255) / 256), (uint32_t)((M + 7) / 8), 1, 256, 1, 1,
               d_logits_, lm_lora_bt_, d_lora_h_, M, eff_V, lm_lora_rank_, lm_lora_scale_);
    // argmax_f32_stage1 scans 1024 logits per workgroup, so the grid must cover the whole vocabulary.
    const int argmax_wg = argmax_stage1_groups(eff_V);
    if ((size_t)argmax_wg > (size_t)std::max(argmax_stage1_groups(cfg_.vocab_size), (cfg_.vocab_size + 7) / 8)) {
        throw std::runtime_error("Fail-closed: lm_head LoRA argmax partials exceed the scratch buffer");
    }
    l0_.launch(k_argmax_s1_, (uint32_t)argmax_wg, (uint32_t)M, 1, 256, 1, 1,
               d_logits_, d_wg_max_val_, d_wg_max_idx_, eff_V, argmax_wg);
    l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, argmax_wg);
}

void Qwen4Engine::attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth) {
    if (loop_depth <= 1) return;
    if (moe_slots_ > 0) throw std::runtime_error("Fail-closed: --loop cannot run with a partial MoE expert cache (--moe-cache-slots)");
    if (!slots_.empty()) {
        throw std::runtime_error("attach_loop_adapter must be called before init_slot_pool");
    }
    if (cfg_.num_layers != 40 || cfg_.hidden_size != 2048 || cfg_.hc_count != 4 ||
        cfg_.ple_layer_idx < 0 || cfg_.ple_layer_idx >= 12) {
        throw std::runtime_error("LoopAdapter: incompatible base Qwen4 geometry");
    }
    for (int l = 12; l < 28; ++l) {
        bool expect_qsa = (l == 15 || l == 19 || l == 23 || l == 27);
        if (layers_[l].is_linear == expect_qsa) {
            throw std::runtime_error("LoopAdapter: base core layer type mismatch at layer " + std::to_string(l));
        }
    }

    bool zero_gates = (std::getenv("XE_LOOP_ZERO_GATES") != nullptr &&
                       std::string(std::getenv("XE_LOOP_ZERO_GATES")) == "1");
    Q4LoopHostBundle host = load_qwen4_loop_bundle_host(loop_dir, loop_depth, zero_gates);

    const size_t k_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * k_row().data;
    const size_t v_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * v_row().data;
    const size_t kv_scale_local   = (size_t)max_seq_ * qsa_hkv_local_ * kv_scale_row();
    const size_t kpool_bytes      = (size_t)((max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim * 2;
    const size_t gdn_c_qkv        = (size_t)(2 * gdn_hk_local_ * cfg_.gdn_k_head_dim + gdn_hv_local_ * cfg_.gdn_v_head_dim);
    const size_t M_scratch        = (size_t)max_batch_;
    size_t weight_bytes = host.entry_a_t.size() * 2 + host.entry_b_t.size() * 2 +
                          host.norm_a.size() * 4 + host.norm_s.size() * 4;
    for (int mi = 0; mi < 4; ++mi) {
        weight_bytes += host.mixers[mi].mix_a_t.size() * 2 + host.mixers[mi].mix_b_t.size() * 2 +
                        host.mixers[mi].norm.size() * 4;
    }
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        const auto& hg = host.extra_passes[(size_t)pi];
        weight_bytes += hg.gs_tanh.size() * 4 + hg.gm_tanh.size() * 4;
        for (int mi = 0; mi < 4; ++mi) {
            weight_bytes += hg.gamma_tanh[mi].size() * 4 + hg.one_plus_dkappa[mi].size() * 4;
        }
    }
    const size_t save_rows = (size_t)std::min(max_decode_batch_, kMaxSingleVerifyM);
    const size_t gdn_state_bytes = gdn_sstate_layer_bytes() + 16ULL * gdn_c_qkv * 2 +
                                   save_rows * gdn_c_qkv * 2 +
                                   save_rows * (2 * gdn_hv_local_) * 2;
    const size_t qsa_state_bytes = k_per_qsa_local + v_per_qsa_local + 2ULL * kv_scale_local + 64ULL * cfg_.indexer_head_dim * 2 + kpool_bytes;
    const size_t extra_state_bytes = (size_t)(loop_depth - 1) * (12ULL * gdn_state_bytes + 4ULL * qsa_state_bytes);
    const size_t scratch_bytes = M_scratch * (8192ULL * 2 * 2 + 16384ULL * 4 + 128ULL * 4 + 8192ULL * 4 + 2ULL * 4 * 4);
    const size_t loop_vram_need = weight_bytes + extra_state_bytes + scratch_bytes;
    l0_.check_vram_budget(loop_vram_need, "--loop extra passes (lower --max-seq, or use --loop-depth 2)");
    const size_t vram_before_loop = l0_.alloc_device_bytes_;

    mod_loop_ = l0_.load_module(kernel_dir, "qwen4_loop", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_loop_entry_prep_ = l0_.get_kernel(mod_loop_, "qwen4_loop_entry_prep");
    k_loop_mixer_prep_ = l0_.get_kernel(mod_loop_, "qwen4_loop_mixer_prep");
    k_loop_lr_down_    = l0_.get_kernel(mod_loop_, "qwen4_loop_lr_down");
    k_loop_lr_up_      = l0_.get_kernel(mod_loop_, "qwen4_loop_lr_up");
    k_loop_entry_fin_  = l0_.get_kernel(mod_loop_, "qwen4_loop_entry_finalize");
    k_loop_mixer_fin_  = l0_.get_kernel(mod_loop_, "qwen4_loop_mixer_finalize");

    auto upload_raw = [&](const void* src, size_t nbytes) -> void* {
        void* dst = l0_.alloc_device(nbytes, 64);
        l0_.h2d(dst, src, nbytes);
        return dst;
    };

    loop_.enabled    = true;
    loop_.num_passes = host.num_passes;
    loop_.zero_gates = zero_gates;
    loop_.sha256     = host.sha256;
    loop_.entry_a_t  = upload_raw(host.entry_a_t.data(), host.entry_a_t.size() * 2);
    loop_.entry_b_t  = upload_raw(host.entry_b_t.data(), host.entry_b_t.size() * 2);
    loop_.norm_a     = upload_raw(host.norm_a.data(),    host.norm_a.size() * 4);
    loop_.norm_s     = upload_raw(host.norm_s.data(),    host.norm_s.size() * 4);
    for (int mi = 0; mi < 4; ++mi) {
        loop_.mixers[mi].mix_a_t = upload_raw(host.mixers[mi].mix_a_t.data(), host.mixers[mi].mix_a_t.size() * 2);
        loop_.mixers[mi].mix_b_t = upload_raw(host.mixers[mi].mix_b_t.data(), host.mixers[mi].mix_b_t.size() * 2);
        loop_.mixers[mi].norm    = upload_raw(host.mixers[mi].norm.data(),    host.mixers[mi].norm.size() * 4);
    }
    loop_.extra_passes.resize((size_t)(loop_depth - 1));
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        auto& pg = loop_.extra_passes[(size_t)pi];
        const auto& hg = host.extra_passes[(size_t)pi];
        pg.gs_tanh = upload_raw(hg.gs_tanh.data(), hg.gs_tanh.size() * 4);
        pg.gm_tanh = upload_raw(hg.gm_tanh.data(), hg.gm_tanh.size() * 4);
        for (int mi = 0; mi < 4; ++mi) {
            pg.gamma_tanh[mi]      = upload_raw(hg.gamma_tanh[mi].data(),      hg.gamma_tanh[mi].size() * 4);
            pg.one_plus_dkappa[mi] = upload_raw(hg.one_plus_dkappa[mi].data(), hg.one_plus_dkappa[mi].size() * 4);
        }
    }
    l0_.sync();

    // Allocate 16*(T-1) isolated extra-pass layer states aliasing read-only weights from layers_[12..27].
    loop_pass_layers_.clear();
    loop_pass_layers_.reserve((size_t)(loop_depth - 1) * 16u);
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        for (int l = 12; l < 28; ++l) {
            Q4LayerWeights lw = layers_[l]; // alias read-only weights
            lw.has_ple = false;
            lw.ple_conv_ring = nullptr;
            if (lw.is_linear) {
                lw.S_state      = l0_.alloc_device(gdn_sstate_layer_bytes(), 64);
                lw.conv_ring    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
                lw.raw_qkv_save = l0_.alloc_device(save_rows * gdn_c_qkv * 2, 64);
                lw.ab_save      = l0_.alloc_device(save_rows * (2 * gdn_hv_local_) * 2, 64);
            } else {
                lw.k_cache        = l0_.alloc_device(k_per_qsa_local, 64);
                lw.v_cache        = l0_.alloc_device(v_per_qsa_local, 64);
                if (kv_scaled()) {
                    lw.k_scale    = l0_.alloc_device(kv_scale_local, 64);
                    lw.v_scale    = l0_.alloc_device(kv_scale_local, 64);
                }
                if (kv_layout_.has_k_sink()) lw.k_sink = l0_.alloc_device(kv_sink_bytes(true, qsa_hkv_local_), 64);
                if (kv_layout_.has_v_sink()) lw.v_sink = l0_.alloc_device(kv_sink_bytes(true, qsa_hkv_local_), 64);
                lw.idx_raw_k_ring = l0_.alloc_device(64ULL * cfg_.indexer_head_dim * 2, 64);
                lw.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
            }
            loop_pass_layers_.push_back(lw);
        }
    }

    // Allocate per-token loop scratch buffers for up to max_batch_ rows.
    const size_t M = (size_t)max_batch_;
    d_loop_anchor_ = l0_.alloc_device(M * 8192ULL * 2ULL, 64);
    d_loop_sp_     = l0_.alloc_device(M * 8192ULL * 2ULL, 64);
    d_loop_cat_    = l0_.alloc_device(M * 16384ULL * 4ULL, 64);
    d_loop_u128_   = l0_.alloc_device(M * 128ULL * 4ULL, 64);
    d_loop_delta_  = l0_.alloc_device(M * 8192ULL * 4ULL, 64);
    d_loop_rms_a_  = l0_.alloc_device(M * 4ULL * 4ULL, 64);
    d_loop_rms_ns_ = l0_.alloc_device(M * 4ULL * 4ULL, 64);

    reset_state();
    if (tp_rank_ == 0) {
        const double delta_gib = (double)(l0_.alloc_device_bytes_ - vram_before_loop) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[loop] enabled T=%d (core L12..27, +%zu extra layer states, sha256=%.12s, zero_gates=%s, +%.2f GiB VRAM -> total %.2f GiB)\n",
                    loop_.num_passes, loop_pass_layers_.size(), loop_.sha256.c_str(),
                    zero_gates ? "ON" : "off", delta_gib,
                    (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
}

void Qwen4Engine::launch_loop_entry(int pass_idx, void* A, void* S_prev, void* out_bf16, int rows) {
    const auto& pg = loop_.extra_passes[(size_t)pass_idx];
    const int K_entry = 16384;
    l0_.launch(k_loop_entry_prep_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               A, S_prev, loop_.norm_a, loop_.norm_s,
               d_loop_cat_, d_loop_rms_a_, d_loop_rms_ns_, rows, cfg_.rms_norm_eps);
    l0_.launch(k_loop_lr_down_, 8u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_cat_, loop_.entry_a_t, d_loop_u128_, rows, K_entry);
    l0_.launch(k_loop_lr_up_, 32u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_u128_, loop_.entry_b_t, d_loop_delta_, rows);
    l0_.launch(k_loop_entry_fin_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               A, d_loop_cat_, d_loop_delta_, d_loop_rms_a_, d_loop_rms_ns_,
               pg.gs_tanh, pg.gm_tanh, out_bf16, rows, cfg_.rms_norm_eps);
}

void Qwen4Engine::launch_loop_mixer(int pass_idx, int mixer_idx, void* X_inout, void* S_prev, int rows) {
    const auto& mx = loop_.mixers[(size_t)mixer_idx];
    const auto& pg = loop_.extra_passes[(size_t)pass_idx];
    const int K_mix = cfg_.hc_dim();
    l0_.launch(k_loop_mixer_prep_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               S_prev, mx.norm, d_loop_cat_, rows, cfg_.rms_norm_eps);
    l0_.launch(k_loop_lr_down_, 8u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_cat_, mx.mix_a_t, d_loop_u128_, rows, K_mix);
    l0_.launch(k_loop_lr_up_, 32u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_u128_, mx.mix_b_t, d_loop_delta_, rows);
    l0_.launch(k_loop_mixer_fin_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               X_inout, d_loop_delta_, pg.one_plus_dkappa[mixer_idx], pg.gamma_tanh[mixer_idx],
               X_inout, rows, cfg_.rms_norm_eps);
}

namespace {

bool q4tp_overlap_hc_eligible(const Qwen4Engine& e, const Q4HyperConn& hc) {
    return e.use_w8a16_hc_ && e.cfg_.hidden_size == 2048 && e.cfg_.hc_lowrank == 256 && e.cfg_.hc_count == 4 &&
           e.k_hc_down_w8a16_pre_ != nullptr && e.k_hc_up_w8a16_pre_ != nullptr &&
           q4_is_vnni_row_i8(hc.down_proj) && q4_is_vnni_row_i8(hc.up_proj);
}

} // namespace

// Experimental TP=2 HC microbatching: GDN/QSA/MoE stay untouched. Each HC is split into the
// four disjoint row quarters (two per rank); RS1 can overlap HC0 and AG0 can overlap HC1 in
// bidirectional mode, while the serialized BCS mode orders the same copies for diagnosis. The
// transfer rows live only in persistent d_blk_out_/d_tp_recv_/d_mixed_ or shared h_tp_ag_; the
// 11 events per HC call are reused only after both compute queues and both copy queues drain.
struct Q4TPOverlap {
    struct Copy {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
        ze_event_handle_t signal = nullptr;
        ze_event_handle_t waits[2] = {nullptr, nullptr};
        uint32_t nwait = 0;
    };
    struct RankPlan {
        Qwen4Engine* e = nullptr;
        int hc_calls = 0;
        std::vector<Copy> copies;
    };

    int M = 0;
    int rows = 0;
    int H = 0;
    bool p2p = false;
    bool serial = false;
    bool full = false;
    bool use_int8 = false;
    size_t stride_bytes = 0;
    size_t rs_wire = 0;
    size_t rs_q_stride = 0;
    size_t ag_q_stride = 0;
    RankPlan rp[2];

    Q4TPOverlap(Qwen4Engine* a, Qwen4Engine* b, int M_, bool serial_, bool full_ = false)
        : M(M_), rows(M_ / 4), H(a->cfg_.hidden_size), p2p(a->tp_peer_p2p_), serial(serial_), full(full_),
          use_int8(q4_tp_use_int8(a->tp_prefill_int8_, M_)),
          stride_bytes((size_t)a->tp_slot_stride_),
          rs_wire(q4_tp_int8_wire_bytes((size_t)(M_ / 4) * (size_t)a->cfg_.hidden_size)),
          rs_q_stride((rs_wire + 63u) & ~size_t(63u)),
          ag_q_stride((q4_tp_int8_wire_bytes((size_t)(M_ / 4) * (size_t)(4 * a->cfg_.hidden_size)) + 63u) & ~size_t(63u)) {
        rp[0].e = a;
        rp[1].e = b;
        if (use_int8) {
            if (((size_t)rows * (size_t)H) % (size_t)kQ4TpInt8Block != 0 ||
                2u * rs_q_stride > stride_bytes || 2u * ag_q_stride > 3u * stride_bytes) {
                throw std::runtime_error("Fail-closed: TP overlap INT8 staging layout exceeded recv/ag buffer");
            }
        }
    }

    static void* byte_off(void* base, size_t off) {
        return static_cast<void*>(static_cast<uint8_t*>(base) + off);
    }
    void* rs_recv(Qwen4Engine& e, int t) const { return byte_off(e.d_tp_recv_, (size_t)t * rs_q_stride); }
    void* rs_send(Qwen4Engine& e, int t) const { return byte_off(e.d_tp_recv_, stride_bytes + (size_t)t * rs_q_stride); }
    void* ag_recv(Qwen4Engine& e, int t) const { return byte_off(e.d_tp_recv_, 2u * stride_bytes + (size_t)t * ag_q_stride); }
    void* ag_send(Qwen4Engine& e, int t) const { return byte_off(e.d_tp_recv_, 5u * stride_bytes + (size_t)t * ag_q_stride); }
    void* h_rs(Qwen4Engine& e, int dst_rank, int t) const {
        return byte_off(e.h_tp_ag_, (size_t)dst_rank * stride_bytes + (size_t)t * rs_q_stride);
    }
    void* h_ag(Qwen4Engine& e, int owner_rank, int t) const {
        return byte_off(e.h_tp_ag_, (4u + (size_t)owner_rank * 3u) * stride_bytes + (size_t)t * ag_q_stride);
    }

    static void* bf16_row(void* base, int row, int row_elems) {
        return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)row * (size_t)row_elems);
    }
    static const void* bf16_row_const(const void* base, int row, int row_elems) {
        return static_cast<const void*>(static_cast<const uint16_t*>(base) + (size_t)row * (size_t)row_elems);
    }
    static void* f32_row(void* base, int row, int row_elems) {
        return static_cast<void*>(static_cast<float*>(base) + (size_t)row * (size_t)row_elems);
    }

    void add_copy(int rank, void* dst, const void* src, size_t bytes, ze_event_handle_t signal,
                  ze_event_handle_t w0 = nullptr, ze_event_handle_t w1 = nullptr) {
        Copy c;
        c.dst = dst;
        c.src = src;
        c.bytes = bytes;
        c.signal = signal;
        if (w0) c.waits[c.nwait++] = w0;
        if (w1) c.waits[c.nwait++] = w1;
        rp[(size_t)rank].copies.push_back(c);
    }

    void hc(Qwen4Engine& e, const Q4HyperConn& hc, int full_M) {
        if (full_M != M || rows <= 0 || (rows * 4) != M) {
            throw std::runtime_error("Fail-closed: TP overlap HC row plan mismatch");
        }
        const int rank = (&e == rp[0].e) ? 0 : ((&e == rp[1].e) ? 1 : -1);
        if (rank < 0) throw std::runtime_error("Fail-closed: TP overlap rank is not part of the active plan");
        const int peer_rank = rank ^ 1;
        Qwen4Engine& peer = *rp[(size_t)peer_rank].e;
        RankPlan& plan = rp[(size_t)rank];
        const int j = plan.hc_calls++;
        if (11 * j + 10 >= (int)e.l0_.copy_events_.size() || 11 * j + 10 >= (int)peer.l0_.copy_events_.size()) {
            throw std::runtime_error("Fail-closed: TP overlap copy-event pool exhausted");
        }
        const size_t tile_bytes = (size_t)rows * (size_t)H * 2u;
        auto resolve = [&](Q4TPEvent ev) -> ze_event_handle_t {
            if (ev.rank < 0) return nullptr;
            return rp[(size_t)ev.rank].e->l0_.copy_event((uint32_t)(11 * j + ev.slot));
        };
        q4_tp_hc_schedule(rank, p2p, serial,
            [&](Q4TPWork work, int tile, Q4TPEvent sig_e, Q4TPEvent wait0_e, Q4TPEvent wait1_e) {
                ze_event_handle_t sig = resolve(sig_e);
                ze_event_handle_t w0 = resolve(wait0_e);
                ze_event_handle_t w1 = resolve(wait1_e);
                const int own_row = q4_tp_tile_row(M, rank, tile);
                const int peer_row = q4_tp_tile_row(M, peer_rank, tile);
                switch (work) {
                case Q4TPWork::Start:
                    if (use_int8) {
                        const int n_elems = rows * H;
                        const uint32_t gx_q = (uint32_t)(((size_t)(n_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
                        for (int t = 0; t < 2; ++t) {
                            const int prow = q4_tp_tile_row(M, peer_rank, t);
                            e.l0_.launch(e.k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                                         bf16_row(e.d_blk_out_, prow, H), rs_send(e, t),
                                         e.d_tp_epoch_, e.d_tp_err_, n_elems, 0, 0);
                        }
                    }
                    e.l0_.ccs_barrier_signal(sig);
                    break;
                case Q4TPWork::SendRS: {
                    if (use_int8) {
                        void* dst = p2p ? rs_recv(peer, tile) : h_rs(e, peer_rank, tile);
                        add_copy(rank, dst, rs_send(e, tile), rs_wire, sig, w0, w1);
                    } else {
                        void* dst = p2p ? bf16_row(peer.d_tp_recv_, peer_row, H)
                                        : bf16_row(e.h_tp_ag_, peer_row, H);
                        const void* src = bf16_row_const(e.d_blk_out_, peer_row, H);
                        add_copy(rank, dst, src, tile_bytes, sig, w0, w1);
                    }
                    break;
                }
                case Q4TPWork::PullRS: {
                    if (use_int8) {
                        add_copy(rank, rs_recv(e, tile), h_rs(e, rank, tile), rs_wire, sig, w0, w1);
                    } else {
                        void* dst = bf16_row(e.d_tp_recv_, own_row, H);
                        const void* src = bf16_row_const(e.h_tp_ag_, own_row, H);
                        add_copy(rank, dst, src, tile_bytes, sig, w0, w1);
                    }
                    break;
                }
                case Q4TPWork::HC: {
                    if (w0) e.l0_.ccs_wait(w0);
                    if (w1) e.l0_.ccs_wait(w1);
                    void* sum_buf = bf16_row(e.d_blk_out_, own_row, H);
                    const int n_elems = rows * H;
                    const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 3) + 255u) / 256u);
                    if (use_int8) {
                        e.l0_.launch(e.k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                                     sum_buf, rs_recv(e, tile), e.d_tp_epoch_, e.d_tp_err_, rank, n_elems, 0);
                    } else {
                        void* sum_peer = bf16_row(e.d_tp_recv_, own_row, H);
                        e.l0_.launch(e.k_tp_sum2_, gx, 1u, 1u, 256u, 1u, 1u, sum_buf, sum_peer, rank, n_elems);
                    }
                    e.launch_hc(hc,
                                bf16_row(e.d_hc_state_, own_row, 4 * H),
                                bf16_row(e.d_blk_out_, own_row, H),
                                f32_row(e.d_hc_inj_, own_row, 4),
                                true,
                                bf16_row(e.d_mixed_, own_row, H),
                                f32_row(e.d_hc_inj_, own_row, 4),
                                rows);
                    if (use_int8) {
                        const uint32_t gx_q = (uint32_t)(((size_t)(n_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
                        e.l0_.launch(e.k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                                     bf16_row(e.d_mixed_, own_row, H), ag_send(e, tile),
                                     e.d_tp_epoch_, e.d_tp_err_, n_elems, 0, 1);
                    }
                    e.l0_.ccs_barrier_signal(sig);
                    break;
                }
                case Q4TPWork::SendAG: {
                    if (use_int8) {
                        void* dst = p2p ? ag_recv(peer, tile) : h_ag(e, rank, tile);
                        add_copy(rank, dst, ag_send(e, tile), rs_wire, sig, w0, w1);
                    } else {
                        void* dst = p2p ? bf16_row(peer.d_mixed_, own_row, H)
                                        : bf16_row(e.h_tp_ag_, own_row, H);
                        const void* src = bf16_row_const(e.d_mixed_, own_row, H);
                        add_copy(rank, dst, src, tile_bytes, sig, w0, w1);
                    }
                    break;
                }
                case Q4TPWork::PullAG: {
                    if (use_int8) {
                        add_copy(rank, ag_recv(e, tile), h_ag(e, peer_rank, tile), rs_wire, sig, w0, w1);
                    } else {
                        void* dst = bf16_row(e.d_mixed_, peer_row, H);
                        const void* src = bf16_row_const(e.h_tp_ag_, peer_row, H);
                        add_copy(rank, dst, src, tile_bytes, sig, w0, w1);
                    }
                    break;
                }
                case Q4TPWork::Join:
                    if (w0) e.l0_.ccs_wait(w0);
                    if (w1) e.l0_.ccs_wait(w1);
                    if (use_int8) {
                        const int n_elems = rows * H;
                        const uint32_t gx_d = (uint32_t)(((size_t)(n_elems >> 3) + 255u) / 256u);
                        for (int t = 0; t < 2; ++t) {
                            const int prow = q4_tp_tile_row(M, peer_rank, t);
                            e.l0_.launch(e.k_tp_ag_dequant_i8_, gx_d, 1u, 1u, 256u, 1u, 1u,
                                         bf16_row(e.d_mixed_, prow, H), ag_recv(e, t), e.d_tp_epoch_, n_elems, 0);
                        }
                    }
                    break;
                }
            });
    }

    // Full-layer pipelining: every HC phase consumes the previous block's reduce-scattered
    // quarters, then the two half-batch compute pieces feed the next phase. A null HC is the
    // 4H flush used before PLE and at the layer-stack tail. Event slots are absolute because
    // q4_tp_pipe_phase already includes the phase index in them.
    template<class F>
    int phase(Qwen4Engine& e, const Q4HyperConn* hc, int prev, F block) {
        const bool flush = !hc;
        const int r = e.tp_rank_, p = 1 - r;
        if (r < 0 || r > 1 || rp[(size_t)r].e != &e) {
            throw std::runtime_error("Fail-closed: TP full-overlap rank is not part of the active plan");
        }
        const int i = rp[(size_t)r].hc_calls++;
        const int width = flush ? 4 * H : H;
        if ((i + 1) * q4_pipe_events > (int)e.l0_.copy_events_.size() ||
            (i + 1) * q4_pipe_events > (int)rp[(size_t)p].e->l0_.copy_events_.size()) {
            throw std::runtime_error("Fail-closed: TP full-overlap copy-event pool exhausted");
        }
        auto resolve = [&](Q4TPEvent ev) -> ze_event_handle_t {
            if (ev.rank < 0) return nullptr;
            if (ev.rank > 1 || ev.slot < 0 || ev.slot >= (int)rp[(size_t)ev.rank].e->l0_.copy_events_.size()) {
                throw std::runtime_error("Fail-closed: TP full-overlap event reference out of range");
            }
            return rp[(size_t)ev.rank].e->l0_.copy_event((uint32_t)ev.slot);
        };
        q4_tp_pipe_phase(r, i, prev, p2p, serial, flush,
            [&](Q4PipeOp op, int t, Q4TPEvent s_e, Q4TPEvent a_e, Q4TPEvent b_e) {
                ze_event_handle_t sig = resolve(s_e);
                ze_event_handle_t wa = resolve(a_e);
                ze_event_handle_t wb = resolve(b_e);
                const int own_row = q4_pipe_row(M, r, t);
                const int peer_row = q4_pipe_row(M, p, t);
                const int half_base = t * (M / 2);
                const size_t bytes = (size_t)rows * (size_t)width * sizeof(uint16_t);
                auto wait_ab = [&]() {
                    if (wa) e.l0_.ccs_wait(wa);
                    if (wb) e.l0_.ccs_wait(wb);
                };
                switch (op) {
                case Q4PipeOp::HC: {
                    wait_ab();
                    void* part = bf16_row(e.d_blk_out_, own_row, H);
                    void* inj = f32_row(e.d_hc_inj_, own_row, 4);
                    void* state = bf16_row(e.d_hc_state_, own_row, 4 * H);
                    if (prev >= 0) {
                        const int n_elems = rows * H;
                        const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 3) + 255u) / 256u);
                        if (use_int8) {
                            e.l0_.launch(e.k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                                         part, rs_recv(e, t), e.d_tp_epoch_, e.d_tp_err_, r, n_elems, 0);
                        } else {
                            void* sum_peer = bf16_row(e.d_tp_recv_, own_row, H);
                            e.l0_.launch(e.k_tp_sum2_, gx, 1u, 1u, 256u, 1u, 1u, part, sum_peer, r, n_elems);
                        }
                    }
                    if (flush) {
                        e.l0_.launch(e.k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)rows, 1, 256, 1, 1,
                                     state, part, inj, H);
                    } else {
                        e.launch_hc(*hc, state, part, inj, prev >= 0,
                                    bf16_row(e.d_mixed_, own_row, H), inj, rows);
                    }
                    if (use_int8) {
                        void* src_out = flush ? e.d_hc_state_ : e.d_mixed_;
                        const int ag_elems = rows * width;
                        const uint32_t gx_q = (uint32_t)(((size_t)(ag_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
                        e.l0_.launch(e.k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                                     bf16_row(src_out, own_row, width), ag_send(e, t),
                                     e.d_tp_epoch_, e.d_tp_err_, ag_elems, 0, 1);
                    }
                    e.l0_.ccs_barrier_signal(sig);
                    break;
                }
                case Q4PipeOp::SendAG: {
                    if (use_int8) {
                        const size_t wbytes = q4_tp_int8_wire_bytes((size_t)rows * (size_t)width);
                        void* dst = p2p ? ag_recv(*rp[(size_t)p].e, t) : h_ag(e, r, t);
                        add_copy(r, dst, ag_send(e, t), wbytes, sig, wa, wb);
                    } else {
                        void* src_out = flush ? e.d_hc_state_ : e.d_mixed_;
                        void* dst_out = flush ? rp[(size_t)p].e->d_hc_state_ : rp[(size_t)p].e->d_mixed_;
                        void* dst = nullptr;
                        if (p2p) {
                            dst = bf16_row(dst_out, own_row, width);
                        } else {
                            auto* ag_bank = static_cast<uint16_t*>(e.h_tp_ag_) + e.tp_ag_stride_;
                            dst = bf16_row(ag_bank, own_row, width);
                        }
                        const void* src = bf16_row_const(src_out, own_row, width);
                        add_copy(r, dst, src, bytes, sig, wa, wb);
                    }
                    break;
                }
                case Q4PipeOp::PullAG: {
                    if (use_int8) {
                        const size_t wbytes = q4_tp_int8_wire_bytes((size_t)rows * (size_t)width);
                        add_copy(r, ag_recv(e, t), h_ag(e, p, t), wbytes, sig, wa, wb);
                    } else {
                        auto* ag_bank = static_cast<uint16_t*>(e.h_tp_ag_) + e.tp_ag_stride_;
                        void* dst_out = flush ? e.d_hc_state_ : e.d_mixed_;
                        void* dst = bf16_row(dst_out, peer_row, width);
                        const void* src = bf16_row_const(ag_bank, peer_row, width);
                        add_copy(r, dst, src, bytes, sig, wa, wb);
                    }
                    break;
                }
                case Q4PipeOp::Block:
                    wait_ab();
                    if (use_int8) {
                        const int ag_elems = rows * H;
                        const uint32_t gx_d = (uint32_t)(((size_t)(ag_elems >> 3) + 255u) / 256u);
                        e.l0_.launch(e.k_tp_ag_dequant_i8_, gx_d, 1u, 1u, 256u, 1u, 1u,
                                     bf16_row(e.d_mixed_, peer_row, H), ag_recv(e, t), e.d_tp_epoch_, ag_elems, 0);
                    }
                    block(half_base, bf16_row(e.d_mixed_, half_base, H), bf16_row(e.d_blk_out_, half_base, H));
                    if (use_int8) {
                        const int rs_elems = rows * H;
                        const uint32_t gx_q = (uint32_t)(((size_t)(rs_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
                        e.l0_.launch(e.k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                                     bf16_row(e.d_blk_out_, peer_row, H), rs_send(e, t),
                                     e.d_tp_epoch_, e.d_tp_err_, rs_elems, 0, 0);
                    }
                    e.l0_.ccs_barrier_signal(sig);
                    break;
                case Q4PipeOp::SendRS: {
                    if (use_int8) {
                        void* dst = p2p ? rs_recv(*rp[(size_t)p].e, t) : h_rs(e, p, t);
                        add_copy(r, dst, rs_send(e, t), rs_wire, sig, wa, wb);
                    } else {
                        void* dst = p2p ? bf16_row(rp[(size_t)p].e->d_tp_recv_, peer_row, H)
                                        : bf16_row(e.h_tp_ag_, peer_row, H);
                        const void* src = bf16_row_const(e.d_blk_out_, peer_row, H);
                        add_copy(r, dst, src, (size_t)rows * (size_t)H * sizeof(uint16_t), sig, wa, wb);
                    }
                    break;
                }
                case Q4PipeOp::PullRS: {
                    if (use_int8) {
                        add_copy(r, rs_recv(e, t), h_rs(e, r, t), rs_wire, sig, wa, wb);
                    } else {
                        void* dst = bf16_row(e.d_tp_recv_, own_row, H);
                        const void* src = bf16_row_const(e.h_tp_ag_, own_row, H);
                        add_copy(r, dst, src, (size_t)rows * (size_t)H * sizeof(uint16_t), sig, wa, wb);
                    }
                    break;
                }
                case Q4PipeOp::Wait:
                    wait_ab();
                    if (use_int8 && flush) {
                        const int ag_elems = rows * width;
                        const uint32_t gx_d = (uint32_t)(((size_t)(ag_elems >> 3) + 255u) / 256u);
                        e.l0_.launch(e.k_tp_ag_dequant_i8_, gx_d, 1u, 1u, 256u, 1u, 1u,
                                     bf16_row(e.d_hc_state_, peer_row, width), ag_recv(e, t), e.d_tp_epoch_, ag_elems, 0);
                    }
                    break;
                }
            });
        return i;
    }

    void validate() const {
        if (rp[0].hc_calls != rp[1].hc_calls || rp[0].copies.size() != rp[1].copies.size()) {
            throw std::runtime_error("Fail-closed: TP overlap rank dependency plans differ");
        }
        if (rp[0].hc_calls == 0) throw std::runtime_error("Fail-closed: TP overlap plan recorded no eligible HC calls");
    }

    void issue() {
        const size_t nops = rp[0].copies.size();
        for (size_t i = 0; i < nops; ++i) {
            for (int r = 0; r < 2; ++r) {
                Copy& c = rp[(size_t)r].copies[i];
                rp[(size_t)r].e->l0_.copy_bcs(c.dst, c.src, c.bytes, c.signal, c.nwait, c.waits);
            }
        }
    }

    void reset_events() {
        for (int r = 0; r < 2; ++r) {
            const int n = rp[(size_t)r].hc_calls * (full ? q4_pipe_events : 11);
            for (int i = 0; i < n; ++i) rp[(size_t)r].e->l0_.event_host_reset(rp[(size_t)r].e->l0_.copy_events_[(size_t)i]);
        }
    }

    void signal_events_host() noexcept {
        for (int r = 0; r < 2; ++r) {
            const int n = rp[(size_t)r].hc_calls * (full ? q4_pipe_events : 11);
            const int bound = std::min(n, (int)rp[(size_t)r].e->l0_.copy_events_.size());
            for (int i = 0; i < bound; ++i) (void)zeEventHostSignal(rp[(size_t)r].e->l0_.copy_events_[(size_t)i]);
        }
    }
};

void Qwen4Engine::ensure_prefill_slice_stash() {
    if (d_slice_hc_stash_ == nullptr) {
        const size_t hc_bytes = (size_t)max_batch_ * (size_t)cfg_.hc_dim() * sizeof(uint16_t);
        const size_t ple_bytes = (size_t)max_batch_ * (size_t)cfg_.ple_embed_dim * sizeof(uint16_t);
        const size_t pos_bytes = (size_t)max_batch_ * sizeof(int32_t);
        const size_t mrope_bytes = (size_t)max_batch_ * 3u * sizeof(int32_t);
        l0_.check_vram_budget(hc_bytes + ple_bytes + pos_bytes + mrope_bytes, "prefill layer-slice stash");
        d_slice_hc_stash_ = l0_.alloc_device(hc_bytes, 64);
        d_slice_hc_stash_bytes_ = hc_bytes;
        d_slice_ple_stash_ = l0_.alloc_device(ple_bytes, 64);
        d_slice_ple_stash_bytes_ = ple_bytes;
        d_slice_positions_ = l0_.alloc_device(pos_bytes, 64);
        d_slice_positions_bytes_ = pos_bytes;
        d_slice_mrope_pos_ = l0_.alloc_device(mrope_bytes, 64);
        d_slice_mrope_pos_bytes_ = mrope_bytes;
    }
    if (dflash_taps_ != nullptr && d_slice_dflash_taps_stash_ == nullptr) {
        int n_taps = 0;
        for (int ts : dflash_tap_slot_) {
            if (ts >= 0) n_taps = std::max(n_taps, ts + 1);
        }
        if (n_taps > 0) {
            const size_t tap_bytes = (size_t)n_taps * (size_t)max_batch_ * (size_t)cfg_.hidden_size * sizeof(uint16_t);
            l0_.check_vram_budget(tap_bytes, "prefill layer-slice DFlash taps stash");
            d_slice_dflash_taps_stash_ = l0_.alloc_device(tap_bytes, 64);
            d_slice_dflash_taps_stash_bytes_ = tap_bytes;
        }
    }
}

void Qwen4Engine::enqueue_step_body(int M, int bucket, bool compute_lm_head, bool is_verify, bool compute_topk,
                                    bool replayable, int slice_layer_begin, int slice_layer_end) {
    const bool sliced = (slice_layer_begin >= 0 || slice_layer_end >= 0);
    const int run_begin = sliced ? slice_layer_begin : layer_begin_;
    const int run_end   = sliced ? slice_layer_end : layer_end_;
    const bool is_first_slice = !sliced || (run_begin == layer_begin_);
    const bool is_last_slice  = !sliced || (run_end == layer_end_);
    double t_ple_ms = 0, t_hc_ms = 0, t_gdn_ms = 0, t_qsa_ms = 0, t_moe_ms = 0, t_lmh_ms = 0;
    auto prof_mark = [&](double& acc, std::chrono::steady_clock::time_point& tp) {
        if (!profile_enabled_) return;
        l0_.sync();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    auto tp = std::chrono::steady_clock::now();
    tp_large_slot_ = 0;
    const int H = cfg_.hidden_size;
    // The step reads the GDN state and rings that a commit writes. Under XE_ASYNC_COMMIT that commit can still be
    // in flight on the replay queue, and only a barrier orders one command list behind another. Rank 0 happens to
    // be drained by the drafter's sync; TP ranks 1..N-1 are not.
    l0_.barrier();
    step_decode_rows_ = q4_step_decode_rows(is_verify, max_decode_batch_);
    const bool force_stage_bank0 = (M <= max_decode_batch_);
    int* pos_stage = (sliced && !is_first_slice)
                     ? slice_pos_host_.data()
                     : (force_stage_bank0 ? h_pos_stage_ : cur_pos_stage());
    uint16_t* ple_stage = force_stage_bank0 ? h_ple_stage_ : cur_ple_stage();
    uint16_t* emb_stage = force_stage_bank0 ? h_emb_stage_ : cur_emb_stage();
    if (is_first_slice) {
        l0_.h2d(d_positions_, pos_stage, (size_t)M * sizeof(int));
        if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
        if (owns_layer(cfg_.ple_layer_idx)) l0_.h2d(d_ple_in_, ple_stage, (size_t)M * cfg_.ple_embed_dim * 2);
        if (pp_front()) {
            l0_.h2d(d_emb_in_,    emb_stage, (size_t)M * H * 2);
            // 2. Broadcast [M, 2048] -> [M, 8192]
            l0_.launch(k_embed_rep4_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_emb_in_, d_hc_state_, H);
        }
        if (sliced && !is_last_slice) {
            l0_.d2d(d_slice_positions_, d_positions_, (size_t)M * sizeof(int));
            if (mrope_step_active_) l0_.d2d(d_slice_mrope_pos_, d_mrope_pos_, (size_t)M * 3u * sizeof(int));
            if (owns_layer(cfg_.ple_layer_idx) && cfg_.ple_layer_idx >= run_end) {
                l0_.d2d(d_slice_ple_stash_, d_ple_in_, (size_t)M * cfg_.ple_embed_dim * 2);
            }
        }
    } else {
        // Resuming a paused layer slice: restore live inter-slice tensors from the dedicated stash arena
        // so interleaved decode steps that touched d_hc_state_/d_positions_/d_ple_in_ never clobber us.
        l0_.d2d(d_positions_, d_slice_positions_, (size_t)M * sizeof(int));
        if (mrope_step_active_) l0_.d2d(d_mrope_pos_, d_slice_mrope_pos_, (size_t)M * 3u * sizeof(int));
        l0_.d2d(d_hc_state_, d_slice_hc_stash_, (size_t)M * cfg_.hc_dim() * 2);
        if (owns_layer(cfg_.ple_layer_idx) && cfg_.ple_layer_idx >= run_begin && cfg_.ple_layer_idx < run_end) {
            l0_.d2d(d_ple_in_, d_slice_ple_stash_, (size_t)M * cfg_.ple_embed_dim * 2);
        }
    }

    int commit_flag = is_verify ? 0 : 1;
    int save_flag   = is_verify ? 1 : 0;
    const bool exact_m1 = q4_verify_exact_m1(is_verify, M);

    // Wave 4 D2 (fused decode TP AR) & T1 (prefill sequence-parallel HC) — default ON for TP > 1!
    static const bool no_fused_ar = env_flag_on("XE_NO_TP_FUSED_AR");
    static const bool no_tp_sp    = env_flag_on("XE_NO_TP_SP");
    const bool i8_hc_ok = (!layers_.empty() && q4_is_vnni_row_i8(layers_[layer_begin_].attn_hc.down_proj) &&
                           q4_is_vnni_row_i8(layers_[layer_begin_].attn_hc.up_proj) &&
                           cfg_.hidden_size == 2048 && cfg_.hc_lowrank == 256);
    static const bool force_fused_ar_m8   = env_flag_on("XE_TP_FUSED_AR_M8");
    static const bool force_host_fused_ar = env_switch("XE_TP_HOST_FUSED_AR", false);
    static const bool no_host_fused_m8    = (std::getenv("XE_TP_HOST_FUSED_AR") != nullptr && !force_host_fused_ar);
    // P2P fused AR uses WG(0,0) for all M rows (optimal at M=1).
    // Non-P2P Host-USM: 4-WG parallel qwen4_hc_comb_norm_inj_ar_host_bf16 wins at M=2..16 (-0.11 ms verify on B70),
    // while M=1 serial prefers unfused ar_host_small + 4-WG HC (+1.8 tok/s). XE_TP_HOST_FUSED_AR=0|1 overrides.
    const bool hc_m16_ar_ok = exact_m1 && !layers_.empty() &&
                              hc_m16_single_pass_ok(layers_[layer_begin_].attn_hc) &&
                              hc_m16_single_pass_ok(layers_[layer_begin_].mlp_hc);
    const int  ar_max_m = hc_m16_ar_ok ? kMaxSingleVerifyM : 8;
    const bool fuse_ar  = !no_fused_ar && i8_hc_ok && tp_size_ > 1 &&
                          (tp_peer_p2p_ ? (M == 1 || (force_fused_ar_m8 && M <= ar_max_m))
                                        : ((force_host_fused_ar && M <= ar_max_m) || (!no_host_fused_m8 && M >= 2 && M <= ar_max_m)));
    const bool sp       = !no_tp_sp && tp_size_ > 1 && M > step_decode_rows_ && (M / tp_size_) > 8;
    const int  sp_r0    = (M * tp_rank_) / tp_size_;
    const int  sp_rows  = (M * (tp_rank_ + 1)) / tp_size_ - sp_r0;
    const int  sp_start = std::max(cfg_.ple_layer_idx, 0);
    auto row_bf16 = [&](void* base, int row_elems) {
        return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)sp_r0 * row_elems); };
    auto row_f32 = [&](void* base, int row_elems) {
        return static_cast<void*>(static_cast<float*>(base) + (size_t)sp_r0 * row_elems); };
    auto sp_hc = [&](const Q4HyperConn& hc, bool hp) {
        if (tp_overlap_ && hp && q4tp_overlap_hc_eligible(*this, hc)) {
            tp_overlap_->hc(*this, hc, M);
            return;
        }
        if (hp) tp_reduce_scatter_rows(d_blk_out_, M);
        launch_hc(hc, row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), hp,
                  row_bf16(d_mixed_, H), row_f32(d_hc_inj_, 4), sp_rows);
        tp_all_gather_rows(d_mixed_, d_tp_peer_mixed_, M, H);
    };
    bool pending_ar = false;

    auto flush_hc = [&](bool sp_cur) {
        if (sp_cur) {
            tp_reduce_scatter_rows(d_blk_out_, M);
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)sp_rows, 1, 256, 1, 1,
                       row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), H);
        } else {
            if (pending_ar) {
                enqueue_tp_allreduce(d_blk_out_, M);
                pending_ar = false;
            }
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_hc_state_, d_blk_out_, d_hc_inj_, H);
        }
    };

    auto run_ple = [&](const Q4LayerWeights& lw) {
        launch_ple_linear(d_ple_in_, lw.ple_key_proj, d_ple_key_, M, cfg_.hc_dim(), cfg_.ple_embed_dim, exact_m1);
        launch_ple_linear(d_ple_in_, lw.ple_val_proj, d_ple_val_, M, H, cfg_.ple_embed_dim, exact_m1);
        l0_.launch(k_ple_gate_norm_, (uint32_t)(H == 2048 && M >= 128 ? 1 : 4), (uint32_t)M, 1, 256, 1, 1,
                   d_ple_key_, d_ple_val_, d_hc_state_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                   d_ple_gv_, d_ple_gvn_, H, cfg_.rms_norm_eps);
        int commit_only_0 = 0;
        launch_ple_conv(d_ple_gv_, d_ple_gvn_, lw.ple_conv1d_w, lw.ple_conv_ring, d_hc_state_,
                        d_positions_, M, cfg_.hc_dim(), commit_flag, commit_only_0);
    };

    auto run_attention = [&](const Q4LayerWeights& lw, int M, void* mixed, void* out, void* attn_xr, int row0) {
        auto* positions = static_cast<int*>(d_positions_) + row0;
        if (lw.is_linear) {
            int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv;
            int c_qkv = 2 * Hk * cfg_.gdn_k_head_dim + Hv * cfg_.gdn_v_head_dim, in_stride = c_qkv + Hv * cfg_.gdn_v_head_dim, z_off = c_qkv;
            launch_linear(lw.in_proj_qkvz, mixed, d_qkvz_, M, attn_xr, exact_m1);
            launch_lora_gdn_in(lw, mixed, M);
            static const bool disable_gdn_fused_m1 = env_flag_on("XE_NO_GDN_FUSED_M1");
            static const bool disable_bf16_fast_gdn = env_flag_on("XE_NO_BF16_FAST");
            const bool has_gdn_out_lora = lw.lora[(size_t)qwen4_lora_module_index(Qwen4LoraModule::GDNOutProj)].active();
            if (M == 1 && !save_flag && !has_gdn_out_lora && !disable_gdn_fused_m1 && !disable_bf16_fast_gdn &&
                k_gdn_core_m1_ != nullptr && (H & 127) == 0 && H >= 2048 && ab_stride <= 128) {
                const bool g_is_i8_had = q4_is_i8_tier(lw.gdn_out_proj) && lw.gdn_out_proj.had_block == 128;
                const bool g_use_had = (g_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.gdn_out_proj.bits == 4)) &&
                                       (Hv * 128) == lw.gdn_out_proj.K && !env_flag_on("XE_NO_D1B");
                void* gsigns = g_use_had ? (lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K)) : nullptr;
                void* gy_dst = g_use_had ? d_dense_x_rot_ : d_gdn_y_;
                l0_.launch(k_gdn_core_m1_, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u,
                           mixed, lw.in_proj_ab_w, d_qkvz_, lw.conv1d_w, lw.conv_ring,
                           lw.A_log, lw.dt_bias, lw.S_state, lw.gdn_norm_w, gsigns, gy_dst,
                           positions, H, Hk, Hv, commit_flag, cfg_.rms_norm_eps);
                if (g_use_had) launch_linear(lw.gdn_out_proj, d_gdn_y_, out, 1, d_dense_x_rot_);
                else           launch_linear(lw.gdn_out_proj, d_gdn_y_, out, 1);
            } else if (use_gdn_fast_m8_ && M >= 1 && M <= 8 && !has_gdn_out_lora && !disable_gdn_fused_m1 && !disable_bf16_fast_gdn &&
                       k_gdn_core_m8_ != nullptr && (H & 127) == 0 && H >= 2048 && ab_stride <= 128 &&
                       env_switch("XE_GDN_FUSED_M8", false)) {
                const bool g_is_i8_had = q4_is_i8_tier(lw.gdn_out_proj) && lw.gdn_out_proj.had_block == 128;
                const bool g_use_had = (g_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.gdn_out_proj.bits == 4)) &&
                                       (Hv * 128) == lw.gdn_out_proj.K && !env_flag_on("XE_NO_D1B");
                void* gsigns = g_use_had ? (lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K)) : nullptr;
                void* gy_dst = g_use_had ? d_dense_x_rot_ : d_gdn_y_;
                l0_.launch(k_gdn_core_m8_, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u,
                           mixed, lw.in_proj_ab_w, d_qkvz_, lw.conv1d_w, lw.conv_ring,
                           lw.A_log, lw.dt_bias, lw.S_state, lw.gdn_norm_w, gsigns, gy_dst,
                           save_flag ? lw.raw_qkv_save : d_dummy_,
                           save_flag ? lw.ab_save : d_dummy_,
                           positions, M, H, Hk, Hv, in_stride, ab_stride, commit_flag, save_flag, cfg_.rms_norm_eps);
                if (g_use_had) launch_linear(lw.gdn_out_proj, d_gdn_y_, out, M, d_dense_x_rot_);
                else           launch_linear(lw.gdn_out_proj, d_gdn_y_, out, M);
            } else {
            launch_bf16_linear(mixed, lw.in_proj_ab_w, d_ab_, M, ab_stride, H);
            if (M >= 64 && M > step_decode_rows_ && !save_flag && commit_flag &&
                !env_flag_on("XE_NO_WY_GDN") && !env_flag_on("XE_NO_GDN_L2_PIPE")) {
                launch_gdn_wy_l2_pipe(lw, M, Hk, Hv, c_qkv, in_stride, z_off, ab_stride, commit_flag, out, row0);
            } else {
                bool conv_fused_ab = false;
                if (M > step_decode_rows_ && !save_flag) {
                    int no_commit = 0;
                    l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv + 2047) / 2048), (uint32_t)((M + 15) / 16), 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, positions,
                               M, c_qkv, in_stride, no_commit);
                    if (commit_flag) {
                        l0_.launch(k_gdn_conv_commit_, (uint32_t)((c_qkv + 255) / 256), 3u, 1, 256, 1, 1,
                                   d_qkvz_, lw.conv_ring, positions, M, c_qkv, in_stride);
                    }
                } else if (use_gdn_fast_m8_ && M >= 2 && (M <= 12 || !commit_flag)) {
                    l0_.launch(k_gdn_conv_m8_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_,
                               save_flag ? lw.raw_qkv_save : d_dummy_,
                               d_ab_, save_flag ? lw.ab_save : d_dummy_,
                               positions, M, c_qkv, in_stride, ab_stride, commit_flag, save_flag);
                    conv_fused_ab = true;
                } else {
                    l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_,
                               save_flag ? lw.raw_qkv_save : d_dummy_,
                               d_dummy_, positions, M, c_qkv, in_stride, 0, 0, commit_flag, save_flag);
                }
                if (save_flag && !conv_fused_ab) {
                    l0_.d2d(lw.ab_save, d_ab_, (size_t)M * ab_stride * 2);
                }
                int write_out = 1;
                if (M >= 64 && !env_flag_on("XE_NO_WY_GDN")) {
                    l0_.launch(k_gdn_prep_qkab_, (uint32_t)((M + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                               d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                               d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, M, Hk, Hv, ab_stride);
                    launch_gdn_wy(lw.S_state, M, Hk, Hv, commit_flag);
                } else if (use_gdn_fast_m8_ && M >= 2 && M <= 16) {
                    l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                               d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                               M, Hk, Hv, ab_stride, commit_flag, write_out);
                } else if (!is_verify && M >= 8 && M > minv_m_max_) {
                    // Pipelined recurrence only above the M-invariant range: M <= minv_m_max_ (and verify) runs
                    // the serial step so verify rows match M=1 decode bit for bit.
                    l0_.launch(k_gdn_prep_qkab_, (uint32_t)((M + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                               d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                               d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, M, Hk, Hv, ab_stride);
                    l0_.launch(k_gdn_step_pipe_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                               d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_,
                               lw.S_state, d_gdn_o_, M, Hk, Hv, commit_flag, write_out);
                } else {
                    l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                               d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                               M, Hk, Hv, ab_stride, commit_flag, write_out);
                }
                launch_gdn_output(lw, M, z_off, in_stride, Hv, true, out, exact_m1);
            }
            }
        } else {
            const int end = M > step_decode_rows_ ? pos_stage[row0 + M - 1] : -1;
            const bool depth_mode = (row0 || (tp_overlap_ && tp_overlap_->full)) && end >= 0;
            const int bkt = depth_mode ? depth_bucket(end) : bucket;
            const int max_g = (max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio;
            const Q4QsaChunkShape chunk = depth_mode
                ? q4_qsa_chunk_shape(M, step_decode_rows_, end, max_g, cfg_.qsa_index())
                : step_qsa_shape(M, bucket, replayable, is_verify);
            launch_qsa(lw, mixed, out, M, bkt, attn_xr, chunk, exact_m1, row0);
        }
    };

    auto run_layer = [&](const Q4LayerWeights& lw, int l, bool has_prev, bool next_will_flush, bool allow_dflash_tap) {
        const bool sp_l = sp && l >= sp_start;
        if (l == cfg_.ple_layer_idx) {
            // Flush the previous layer's MLP combine. At layer 0 or the first layer of a pipeline stage the state is
            // already flushed (embedding broadcast / hop payload), so only the PLE add runs.
            if (has_prev) {
                l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                           d_hc_state_, d_blk_out_, d_hc_inj_, H);
                has_prev = false;
            }

            // PLE Layer 1!
            run_ple(lw);
        }

        if (l == cfg_.ple_layer_idx) prof_mark(t_ple_ms, tp);
        // Attention HC (fuses previous layer MLP combine when l != 0 and l != ple_layer_idx).
        // attn_xr: d_mixed_ already FWHT-rotated for the block's first XeBit4 linear (XE_HC_FAST), or nullptr.
        void* attn_xr = nullptr;
        if (sp_l) sp_hc(lw.attn_hc, has_prev);
        else {
            void* rs = attn_hc_rot_signs(lw, M, exact_m1);
            attn_xr = launch_hc(lw.attn_hc, d_hc_state_, d_blk_out_, d_hc_inj_, has_prev, d_mixed_, d_hc_inj_, M,
                                pending_ar && has_prev, rs ? d_dense_x_rot_ : nullptr, rs, exact_m1);
        }
        pending_ar = false;
        if (allow_dflash_tap && !dflash_tap_slot_.empty() && dflash_tap_slot_[l] >= 0) {
            // DFlash-2 feature tap: full HC-mixed attention input rows of layer l (= target layer l-1, feat_tap=1).
            l0_.d2d(static_cast<uint16_t*>(dflash_taps_) + (size_t)dflash_tap_slot_[l] * max_batch_ * H,
                    d_mixed_, (size_t)M * H * 2);
        }

        prof_mark(t_hc_ms, tp);
        run_attention(lw, M, d_mixed_, d_blk_out_, attn_xr, 0);
        if (fuse_ar) pending_ar = true; else if (!sp_l) enqueue_tp_allreduce(d_blk_out_, M);
        if (lw.is_linear) prof_mark(t_gdn_ms, tp);
        else              prof_mark(t_qsa_ms, tp);

        // MLP HC (fuses attention residual combine!) + MoE. mlp_xr: d_mixed_ rotated for the MoE (XE_HC_FAST).
        void* mlp_xr = nullptr;
        if (sp_l) sp_hc(lw.mlp_hc, true);
        else {
            void* rs = mlp_hc_rot_signs(lw, M, exact_m1);
            mlp_xr = launch_hc(lw.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M, pending_ar,
                               rs ? d_moe_x_rot_ : nullptr, rs, exact_m1);
        }
        pending_ar = false;
        prof_mark(t_hc_ms, tp);
        launch_moe(lw, d_mixed_, d_blk_out_, M, mlp_xr != nullptr, exact_m1);
        const bool next_comb_norm = !next_will_flush;
        if (fuse_ar && next_comb_norm) pending_ar = true;
        else if (sp && (next_will_flush ? (l >= sp_start) : (l + 1 >= sp_start))) { /* reduce-scatter runs at flush or consumer */ }
        else enqueue_tp_allreduce(d_blk_out_, M);
        prof_mark(t_moe_ms, tp);
    };

    const bool full = tp_overlap_ && tp_overlap_->full;
    if (full) {
        int prev = -1;
        auto flush_full = [&]() {
            tp_overlap_->phase(*this, nullptr, prev, [](int, void*, void*) {});
            prev = -1;
        };
        for (int l = layer_begin_; l < layer_end_; ++l) {
            const auto& lw = layers_[(size_t)l];
            if (l == cfg_.ple_layer_idx) {
                if (prev >= 0) flush_full();
                run_ple(lw);
            }
            prev = tp_overlap_->phase(*this, &lw.attn_hc, prev, [&](int off, void* x, void* y) {
                if (!dflash_tap_slot_.empty() && dflash_tap_slot_[(size_t)l] >= 0) {
                    l0_.d2d(static_cast<uint16_t*>(dflash_taps_) + ((size_t)dflash_tap_slot_[(size_t)l] * max_batch_ + off) * H,
                            x, (size_t)(M / 2) * H * 2);
                }
                run_attention(lw, M / 2, x, y, nullptr, off);
            });
            prev = tp_overlap_->phase(*this, &lw.mlp_hc, prev, [&](int, void* x, void* y) {
                launch_moe(lw, x, y, M / 2, false);
            });
        }
        flush_full();
    } else if (!loop_.enabled) {
        for (int l = run_begin; l < run_end; ++l) {
            bool next_flush = (l + 1 == run_end) || (l + 1 == cfg_.ple_layer_idx);
            run_layer(layers_[l], l, l > run_begin, next_flush, true);
        }
    } else {
        static const bool tap_last = (std::getenv("XE_LOOP_DFLASH_TAP_LAST") != nullptr &&
                                      std::string(std::getenv("XE_LOOP_DFLASH_TAP_LAST")) == "1");
        const int loop_rows = sp ? sp_rows : M;
        void* hc_slice      = sp ? row_bf16(d_hc_state_, 4 * H) : d_hc_state_;
        const size_t hc_bytes = (size_t)loop_rows * 8192ULL * 2ULL;

        // 1. Prelude L0..L11
        for (int l = 0; l < 12; ++l) {
            bool next_flush = (l + 1 == cfg_.ple_layer_idx) || (l == 11);
            run_layer(layers_[l], l, l > 0, next_flush, true);
        }
        flush_hc(sp);
        l0_.d2d(d_loop_anchor_, hc_slice, hc_bytes);

        // 2. Pass 0: core L12..L27 (stock layers_[12..27])
        for (int l = 12; l < 28; ++l) {
            bool next_flush = (l == 27);
            run_layer(layers_[l], l, l > 12, next_flush, !tap_last);
        }
        flush_hc(sp);
        l0_.d2d(d_loop_sp_, hc_slice, hc_bytes);

        // 3. Extra passes p = 1..T-1: isolated per-pass states + workspace entry + 4 mixers
        for (int p = 1; p < loop_.num_passes; ++p) {
            const int pi = p - 1;
            launch_loop_entry(pi, d_loop_anchor_, d_loop_sp_, hc_slice, loop_rows);
            bool has_prev_l = false;
            for (int k = 0; k < 16; ++k) {
                const int l = 12 + k;
                const int mi = Q4LoopGpuWeights::mixer_index(l);
                if (mi >= 0) {
                    if (has_prev_l) flush_hc(sp);
                    launch_loop_mixer(pi, mi, hc_slice, d_loop_sp_, loop_rows);
                    has_prev_l = false;
                }
                bool next_is_mixer = (l + 1 < 28) && (Q4LoopGpuWeights::mixer_index(l + 1) >= 0);
                bool next_flush = (l == 27) || next_is_mixer;
                bool tap_ok = tap_last && (p == loop_.num_passes - 1);
                run_layer(loop_pass_layers_[(size_t)pi * 16u + (size_t)k], l, has_prev_l, next_flush, tap_ok);
                has_prev_l = true;
            }
            flush_hc(sp);
            if (p + 1 < loop_.num_passes) {
                l0_.d2d(d_loop_sp_, hc_slice, hc_bytes);
            }
        }

        // 4. Coda L28..L39
        for (int l = 28; l < cfg_.num_layers; ++l) {
            bool next_flush = (l + 1 == cfg_.num_layers);
            run_layer(layers_[l], l, l > 28, next_flush, true);
        }
    }

    // Final layer MLP combine -> save pre-mixer residual for MTP if needed!
    // The full-overlap tail flush has already combined and all-gathered these rows.
    if (!full) {
        if (sp) {
            tp_reduce_scatter_rows(d_blk_out_, M);
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)sp_rows, 1, 256, 1, 1,
                       row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), H);
            tp_all_gather_rows(d_hc_state_, d_tp_peer_state_, M, 4 * H);
        } else {
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_hc_state_, d_blk_out_, d_hc_inj_, H);
        }
    }

    if (sliced && !is_last_slice) {
        // Stash flushed [M, 4*H] HC state (and any DFlash taps written in this slice) before yielding to decode.
        l0_.d2d(d_slice_hc_stash_, d_hc_state_, (size_t)M * cfg_.hc_dim() * 2);
        if (dflash_taps_ != nullptr && d_slice_dflash_taps_stash_ != nullptr) {
            for (int l = run_begin; l < run_end; ++l) {
                const int ts = dflash_tap_slot_[(size_t)l];
                if (ts >= 0) {
                    const size_t off_elems = (size_t)ts * (size_t)max_batch_ * (size_t)H;
                    l0_.d2d(static_cast<uint16_t*>(d_slice_dflash_taps_stash_) + off_elems,
                            static_cast<uint16_t*>(dflash_taps_) + off_elems,
                            (size_t)M * (size_t)H * 2);
                }
            }
        }
        return;
    }
    if (sliced && !is_first_slice && dflash_taps_ != nullptr && d_slice_dflash_taps_stash_ != nullptr) {
        // Final slice complete: restore earlier slices' DFlash taps so df->ingest_context() reads all taps intact.
        for (int l = layer_begin_; l < run_begin; ++l) {
            const int ts = dflash_tap_slot_[(size_t)l];
            if (ts >= 0) {
                const size_t off_elems = (size_t)ts * (size_t)max_batch_ * (size_t)H;
                l0_.d2d(static_cast<uint16_t*>(dflash_taps_) + off_elems,
                        static_cast<uint16_t*>(d_slice_dflash_taps_stash_) + off_elems,
                        (size_t)M * (size_t)H * 2);
            }
        }
    }

    if (cfg_.has_mtp && tp_rank_ == 0) {
        l0_.d2d(d_h_pre_mixer_, d_hc_state_, (size_t)M * cfg_.hc_dim() * 2);
        if (M <= max_decode_batch_) {
            void* slot_h = (!slots_.empty() && active_slot_ >= 0 && active_slot_ < (int)slots_.size())
                           ? slots_[active_slot_].mtp_h_save : slot0_mtp_h_save_;
            if (slot_h) l0_.d2d(slot_h, d_hc_state_, (size_t)M * cfg_.hc_dim() * 2);
        }
    }

    if (ue_device_count_ && M <= max_decode_batch_ && !slice_in_flight_) {
        ue_enqueue_popcount_clear();
    }

    // A non-final pipeline stage ends here: d_hc_state_ [M, hc_dim] BF16, flushed, is the hop payload.
    if (!compute_lm_head || !pp_back()) {
        if (profile_enabled_) {
            if (full) {
                std::fprintf(stderr, "[PROFILE M=%d b=%d NO-LMH] full-overlap layer phases are event-interleaved and not separately timed\n", M, bucket);
            } else {
                double tot = t_ple_ms + t_hc_ms + t_gdn_ms + t_qsa_ms + t_moe_ms;
                std::fprintf(stderr, "[PROFILE M=%d b=%d NO-LMH] tot=%.2fms | PLE=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f\n",
                             M, bucket, tot, t_ple_ms, t_hc_ms, t_gdn_ms, t_qsa_ms, t_moe_ms);
            }
        }
        return;
    }

    int lm_M = is_verify ? M : 1;
    void* src_hc = is_verify
                   ? d_hc_state_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hc_state_) + (size_t)(M - 1) * cfg_.hc_dim());

    // Final Hyper-Connection mixer -> [lm_M, 2048]
    launch_hc(final_mixer_, src_hc, nullptr, nullptr, false, d_mixed_, nullptr, lm_M, false, nullptr, nullptr, exact_m1);

    // Target lm_head (per-row INT8 by default; exact BF16 with --bf16-head / XE_BF16_LMH=1)
    enqueue_lm_head(d_mixed_, lm_M, /*use_shadow_draft=*/false, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (!full) prof_mark(t_lmh_ms, tp);
    if (profile_enabled_) {
        if (full) {
            std::fprintf(stderr, "[PROFILE M=%d b=%d] full-overlap layer phases are event-interleaved and not separately timed\n", M, bucket);
        } else {
            double tot = t_ple_ms + t_hc_ms + t_gdn_ms + t_qsa_ms + t_moe_ms + t_lmh_ms;
            std::fprintf(stderr, "[PROFILE M=%d b=%d] tot=%.2fms | PLE=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f LMH=%.2f\n",
                         M, bucket, tot, t_ple_ms, t_hc_ms, t_gdn_ms, t_qsa_ms, t_moe_ms, t_lmh_ms);
        }
    }
}

void Qwen4Engine::enable_dflash_taps(const std::vector<int>& target_layer_ids) {
    if (dflash_taps_ != nullptr) throw std::runtime_error("DFlash taps are already enabled");
    // Step graphs recorded before this call hold no tap copies: refuse rather than replay them.
    bool recorded = !graph_step_.empty();
    for (auto& s : graph_m1_) for (auto& b : s) for (auto* cl : b) recorded = recorded || (cl != nullptr);
    for (auto& s : graph_verify_) for (auto& m : s) for (auto& b : m) for (auto* cl : b) recorded = recorded || (cl != nullptr);
    if (recorded) throw std::runtime_error("enable_dflash_taps must run before the first forward (step graphs already recorded)");
    std::vector<int> slot((size_t)cfg_.num_layers, -1);
    for (size_t j = 0; j < target_layer_ids.size(); ++j) {
        const int L = target_layer_ids[j];
        if (L < 0 || L + 1 >= cfg_.num_layers || slot[(size_t)L + 1] >= 0) {
            throw std::runtime_error("DFlash target layer out of range or duplicated: " + std::to_string(L));
        }
        slot[(size_t)L + 1] = (int)j;
    }
    const size_t bytes = target_layer_ids.size() * (size_t)max_batch_ * (size_t)cfg_.hidden_size * 2;
    l0_.check_vram_budget(bytes, "DFlash taps");
    dflash_taps_ = l0_.alloc_device(bytes, 64);
    l0_.memset_zero(dflash_taps_, bytes);
    l0_.sync();
    dflash_tap_slot_ = std::move(slot);
}

ze_command_list_handle_t Qwen4Engine::get_or_record_m1_graph(int bucket, bool compute_topk) {
    int s = active_slot_;
    auto& g = graph_m1_[s][bucket][compute_topk ? 1 : 0];
    if (g != nullptr) return g;
    auto cl = l0_.begin_record();
    enqueue_step_body(1, bucket, /*compute_lm_head=*/true, /*is_verify=*/false, compute_topk);
    l0_.end_record(cl);
    g = cl;
    return cl;
}

ze_command_list_handle_t Qwen4Engine::get_or_record_verify_graph(int M, int bucket, bool compute_topk) {
    int s = active_slot_;
    auto& g = graph_verify_[s][M][bucket][compute_topk ? 1 : 0];
    if (g != nullptr) return g;
    auto cl = l0_.begin_record();
    enqueue_step_body(M, bucket, /*compute_lm_head=*/true, /*is_verify=*/true, compute_topk);
    l0_.end_record(cl);
    g = cl;
    return cl;
}

void Qwen4Engine::warmup_graphs(int max_verify_m, bool include_topk) {
    if (!use_graph_replay_ || l0_.ts_enabled_) return;
    if (env_flag_on("XE_NO_WARMUP_GRAPHS")) return;
    auto t0 = std::chrono::steady_clock::now();
    const bool topk_greedy = (tp_size_ > 1);
    const int max_m = std::clamp(max_verify_m, 1, std::min(max_decode_batch_, kMaxSingleVerifyM));
    const int max_b = (max_seq_ > cfg_.qsa_index().first_sparse_pos()) ? 2 : ((max_seq_ > 512) ? 1 : 0);
    int n_rec = 0;
    for (int b = 0; b <= max_b; ++b) {
        get_or_record_m1_graph(b, topk_greedy);
        ++n_rec;
        if (include_topk && !topk_greedy) {
            get_or_record_m1_graph(b, true);
            ++n_rec;
        }
        for (int m = 2; m <= max_m; ++m) {
            get_or_record_verify_graph(m, b, topk_greedy);
            ++n_rec;
            if (include_topk && !topk_greedy) {
                get_or_record_verify_graph(m, b, true);
                ++n_rec;
            }
        }
    }
    for (int n = 1; n <= max_m; ++n) {
        get_or_record_commit_graph(n);
        ++n_rec;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (tp_rank_ == 0) {
        std::fprintf(stderr, "[Qwen4] Pre-recorded %d replay graphs (M=1..%d, buckets=0..%d) in %.1f ms\n",
                     n_rec, max_m, max_b, ms);
    }
}

void Qwen4Engine::ue_reset_forward() {
    if (!ue_collect_) return;
    if (!ue_seen_.empty()) std::fill(ue_seen_.begin(), ue_seen_.end(), 0);
    ue_last_mean_ = ue_last_min_ = ue_last_max_ = ue_last_layers_ = 0;
}

void Qwen4Engine::ue_enqueue_popcount_clear() {
    if (!ue_device_count_ || d_ue_bitmap_ == nullptr || d_ue_out_ == nullptr ||
        h_ue_out_ == nullptr || k_ue_popcount_clear_ == nullptr) {
        return;
    }
    l0_.launch(k_ue_popcount_clear_, 1u, 1u, 1u, 64u, 1u, 1u,
               d_ue_bitmap_, d_ue_out_, cfg_.num_layers);
    l0_.d2h(h_ue_out_, d_ue_out_, 4u * sizeof(uint32_t));
}

void Qwen4Engine::ue_finish_forward(int M, bool is_verify) {
    if (!ue_collect_ || M > max_decode_batch_) return;
    if (ue_device_count_) {
        if (h_ue_out_ == nullptr) return;
        UeBitmapSummary s{};
        s.sum = h_ue_out_[0];
        s.min_u = h_ue_out_[1];
        s.max_u = h_ue_out_[2];
        s.active_layers = h_ue_out_[3];
        if (s.active_layers == 0u) return;
        ue_last_layers_ = static_cast<int>(s.active_layers);
        ue_last_min_ = static_cast<int>(s.min_u);
        ue_last_max_ = static_cast<int>(s.max_u);
        ue_last_mean_ = s.rounded_mean();
        return;
    }
    if (h_ue_ids_ == nullptr) return;
    long long usum = 0;
    int umin = cfg_.num_experts + 1, umax = 0, nlayers = 0;
    std::vector<uint8_t> seen((size_t)cfg_.num_experts);
    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        if (!ue_seen_[(size_t)layer]) continue;
        std::fill(seen.begin(), seen.end(), 0);
        const int* ids = h_ue_ids_ + (size_t)layer * max_decode_batch_ * cfg_.top_k;
        int uniq = 0;
        for (int i = 0; i < M * cfg_.top_k; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= cfg_.num_experts) {
                throw std::runtime_error("Fail-closed: unique-expert telemetry saw expert id outside [0, E)");
            }
            if (!seen[(size_t)e]) { seen[(size_t)e] = 1; ++uniq; }
        }
        usum += uniq;
        umin = std::min(umin, uniq);
        umax = std::max(umax, uniq);
        ++nlayers;
    }
    if (nlayers == 0) return;
    ue_last_layers_ = nlayers;
    ue_last_min_ = umin;
    ue_last_max_ = umax;
    ue_last_mean_ = (int)((usum + nlayers / 2) / nlayers);
    if (ue_print_) std::fprintf(stderr, "[MoE-U] M=%d verify=%d layers=%d U_mean=%d U_min=%d U_max=%d\n",
                 M, is_verify ? 1 : 0, nlayers, ue_last_mean_, ue_last_min_, ue_last_max_);
}

void Qwen4Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                int* out_next_tokens, bool compute_lm_head,
                                float* dump_last_logits, bool is_verify, bool compute_topk) {
    check_not_poisoned();
    eval_prefill_rows_ = 0;
    ue_reset_forward();
    if (M < 1 || M > max_batch_) throw std::runtime_error("Qwen4Engine::forward_batch M out of range");
    if (is_verify && M > std::min(max_decode_batch_, kMaxSingleVerifyM)) {
        throw std::runtime_error("Fail-closed: single-slot verify M=" + std::to_string(M) +
                                 " exceeds max single-slot verify batch " + std::to_string(std::min(max_decode_batch_, kMaxSingleVerifyM)));
    }
    int pos0 = positions[0];
    int pos_max = positions[M - 1];
    if (pos_max >= max_seq_) throw std::runtime_error("Position exceeds max_seq");
    ensure_slot_kv_capacity(active_slot_, pos_max + 1);

    // 1. Host embed + N-gram PLE gather (~1 us decode, ~100 us prefill!)
    gather_host_inputs(tok_ids, pos0, M, !is_verify);
    int bucket = depth_bucket(pos_max);
    // TP ranks always compute their local top-64: the group merges them for the argmax.
    const bool topk = compute_topk || tp_size_ > 1;

    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && compute_lm_head && M == 1 && !is_verify) {
        try {
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_m1_graph(bucket, topk));
            ue_finish_forward(M, is_verify);
            topk_ready_ = topk;
            if (out_next_tokens) out_next_tokens[0] = h_out_tok_[0];
            if (dump_last_logits != nullptr) {
                l0_.d2h(ensure_logits_d2h_stage((size_t)cfg_.vocab_size), d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
                l0_.sync();
                std::memcpy(dump_last_logits, logits_d2h_stage_.get(), (size_t)cfg_.vocab_size * sizeof(float));
            }
            return;
        } catch (...) {
            recover_step_on_error(true);
            throw;
        }
    }
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && compute_lm_head && is_verify && M >= 1 && M <= std::min(max_decode_batch_, kMaxSingleVerifyM)) {
        try {
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_verify_graph(M, bucket, topk));
            ue_finish_forward(M, is_verify);
            topk_ready_ = topk;
            if (out_next_tokens) {
                for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
            }
            if (dump_last_logits != nullptr) {
                void* last_lg = static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size;
                l0_.d2h(ensure_logits_d2h_stage((size_t)cfg_.vocab_size), last_lg, (size_t)cfg_.vocab_size * sizeof(float));
                l0_.sync();
                std::memcpy(dump_last_logits, logits_d2h_stage_.get(), (size_t)cfg_.vocab_size * sizeof(float));
            }
            return;
        } catch (...) {
            recover_step_on_error(true);
            throw;
        }
    }

    const PrefillPrefetchHint hint = next_prefill_hint_;
    next_prefill_hint_ = {};
    auto t_ts0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) l0_.ts_begin();
    try {
        {
            const HostScope prof(HostPhase::Submit);
            enqueue_step_body(M, bucket, compute_lm_head, is_verify, topk);
        }
        if (compute_lm_head && dump_last_logits != nullptr) {
            int lm_M = is_verify ? M : 1;
            void* last_lg = static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size;
            l0_.d2h(ensure_logits_d2h_stage((size_t)cfg_.vocab_size), last_lg, (size_t)cfg_.vocab_size * sizeof(float));
        }
        // Overlap CPU embed + PLE n-gram gather of the next prefill chunk into the idle host staging bank
        // while the GPU executes the current chunk on the immediate command list.
        {
            const HostScope prof(HostPhase::Gather);
            prefetch_next_chunk(hint, M, is_verify, compute_lm_head);
        }
        l0_.sync();
        if (compute_lm_head && dump_last_logits != nullptr) {
            std::memcpy(dump_last_logits, logits_d2h_stage_.get(), (size_t)cfg_.vocab_size * sizeof(float));
        }
    } catch (...) {
        recover_step_on_error(false);
        throw;
    }
    ue_finish_forward(M, is_verify);
    if (l0_.ts_enabled_) {
        double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, is_verify ? 1 : 0);
        l0_.ts_dump(tag, wms);
        if (bucket >= 2 && M > step_decode_rows_) {
            int n_tiles = (M + 7) / 8;
            std::vector<int> uc(n_tiles);
            l0_.d2h(uc.data(), d_qsa_union_cnt_, (size_t)n_tiles * sizeof(int));
            l0_.sync();
            int umin = uc[0], umax = uc[0]; long usum = 0;
            for (int v : uc) { umin = std::min(umin, v); umax = std::max(umax, v); usum += v; }
            std::fprintf(stderr, "  [QSA-UNION last-layer] tiles=%d U_mean=%.1f U_min=%d U_max=%d\n",
                         n_tiles, (double)usum / n_tiles, umin, umax);
        }
    }
    imm_dirty_ = false;
    topk_ready_ = compute_lm_head && topk;
    if (!is_verify) eval_prefill_rows_ = M;
    if (compute_lm_head && out_next_tokens) {
        int lm_M = is_verify ? M : 1;
        for (int i = 0; i < lm_M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Qwen4Engine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    check_not_poisoned();
    if (tp_size_ != 1 || layer_begin_ != 0 || layer_end_ != cfg_.num_layers) {
        throw std::runtime_error("Fail-closed: prefill all-row logits require a single full Qwen4 engine");
    }
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest non-verify forward");
    }
    if (rows > max_decode_batch_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    void* src_hc = static_cast<uint16_t*>(d_hc_state_) + (size_t)row0 * cfg_.hc_dim();
    launch_hc(final_mixer_, src_hc, nullptr, nullptr, false, d_mixed_, nullptr, rows,
              false, nullptr, nullptr, false);
    enqueue_lm_head(d_mixed_, rows, /*use_shadow_draft=*/false, /*compute_topk=*/false);
    l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen4Engine::prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M,
                                            int layer_start, int layer_stop,
                                            int* out_next_tokens, bool compute_lm_head,
                                            float* dump_last_logits, bool compute_topk) {
    check_not_poisoned();
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("Qwen4Engine::prefill_chunk_layer_slice M out of range");
    }
    if (layer_start < 0 || layer_stop <= layer_start || layer_stop > cfg_.num_layers) {
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice layer range [" +
                                 std::to_string(layer_start) + ", " + std::to_string(layer_stop) +
                                 ") outside 0.." + std::to_string(cfg_.num_layers));
    }
    // Full-stack chunk needs no stash arena: delegate directly to forward_batch.
    if (layer_start == 0 && layer_stop == cfg_.num_layers) {
        forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits,
                      /*is_verify=*/false, compute_topk);
        return;
    }
    if (tp_size_ > 1 || pp_stage() || loop_.enabled) {
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice requires single-GPU Qwen4 without --tp > 1, --pp, or --loop");
    }

    const bool is_first_slice = (layer_start == 0);
    const bool is_last_slice = (layer_stop == cfg_.num_layers);
    if (is_first_slice) {
        if (slice_in_flight_) {
            throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice started a new chunk while a slice is already in flight");
        }
        const int pos_max = positions[M - 1];
        if (pos_max >= max_seq_) throw std::runtime_error("Position exceeds max_seq");
        ensure_prefill_slice_stash();
        ensure_slot_kv_capacity(active_slot_, pos_max + 1);
        invalidate_prefill_prefetch();
        eval_prefill_rows_ = 0;
        ue_reset_forward();
        gather_host_inputs(tok_ids, positions[0], M, /*commit_hist=*/true);
        slice_in_flight_ = true;
        slice_slot_ = active_slot_;
        slice_M_ = M;
        slice_next_layer_ = 0;
        slice_bucket_ = depth_bucket(pos_max);
        slice_mrope_active_ = mrope_step_active_;
        slice_mrope_pool_prev_ = mrope_pool_prev_;
        slice_pos_host_.assign(positions, positions + M);
    } else {
        if (!slice_in_flight_ || slice_slot_ != active_slot_ || slice_M_ != M || slice_next_layer_ != layer_start) {
            throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice resume mismatch (slot/M/layer boundary)");
        }
        mrope_step_active_ = slice_mrope_active_;
        mrope_pool_prev_ = slice_mrope_pool_prev_;
    }

    const bool topk = compute_topk || tp_size_ > 1;
    try {
        {
            const HostScope prof(HostPhase::Submit);
            enqueue_step_body(M, slice_bucket_, is_last_slice && compute_lm_head, /*is_verify=*/false,
                              topk, /*replayable=*/false, layer_start, layer_stop);
        }
        if (is_last_slice && compute_lm_head && dump_last_logits != nullptr) {
            l0_.d2h(ensure_logits_d2h_stage((size_t)cfg_.vocab_size), d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
        }
        l0_.sync();
        if (is_last_slice && compute_lm_head && dump_last_logits != nullptr) {
            std::memcpy(dump_last_logits, logits_d2h_stage_.get(), (size_t)cfg_.vocab_size * sizeof(float));
        }
    } catch (...) {
        abort_prefill_layer_slice();
        recover_step_on_error(false);
        throw;
    }

    slice_next_layer_ = layer_stop;
    imm_dirty_ = false;
    if (is_last_slice) {
        ue_finish_forward(M, /*is_verify=*/false);
        slice_in_flight_ = false;
        slice_slot_ = -1;
        slice_M_ = 0;
        slice_next_layer_ = 0;
        topk_ready_ = compute_lm_head && topk;
        eval_prefill_rows_ = M;
        if (compute_lm_head && out_next_tokens) out_next_tokens[0] = h_out_tok_[0];
    } else {
        topk_ready_ = false;
    }
}

void Qwen4Engine::enqueue_commit_body(int n_commit, int verify_row) {
    // Explicit barrier so back-to-back deferred multi-slot commits on the replay queue never overlap d_positions_/scratch.
    l0_.barrier();
    const int* pos_src = h_commit_pos_stage_ + (size_t)active_slot_ * (size_t)max_decode_batch_;
    l0_.h2d(d_positions_, pos_src, (size_t)n_commit * sizeof(int));
    {
        const auto& lw = layers_[cfg_.ple_layer_idx];
        int commit_only_1 = 1;
        launch_ple_conv(d_dummy_, static_cast<uint16_t*>(d_ple_gvn_) + (size_t)verify_row * cfg_.hc_dim(),
                        lw.ple_conv1d_w, lw.ple_conv_ring, d_dummy_, d_positions_, n_commit, cfg_.hc_dim(), 1, commit_only_1);
    }
    int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv, c_qkv = 2 * Hk * cfg_.gdn_k_head_dim + Hv * cfg_.gdn_v_head_dim, z0 = 0;
    int commit_ring = 1, save_raw = 0, commit_state = 1, write_out = 0;
    for (int li = 0; li < total_state_layers(); ++li) {
        const auto& lw = state_layer(li);
        if (!lw.is_linear) continue;
        if (use_gdn_fast_m8_ && n_commit >= 2 && n_commit <= 12) {
            l0_.launch(k_gdn_conv_m8_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)n_commit, 1, 256, 1, 1,
                       lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_,
                       d_dummy_, d_dummy_, d_positions_, n_commit, c_qkv, c_qkv, z0, commit_ring, save_raw);
        } else {
            l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                       lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                       d_positions_, n_commit, c_qkv, c_qkv, z0, z0, commit_ring, save_raw);
        }
        if (use_gdn_fast_m8_ && n_commit >= 2 && n_commit <= 16) {
            l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                       d_qkv_conv_, lw.ab_save, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                       n_commit, Hk, Hv, ab_stride, commit_state, write_out);
        } else {
            l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                       d_qkv_conv_, lw.ab_save, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                       n_commit, Hk, Hv, ab_stride, commit_state, write_out);
        }
    }
}

ze_command_list_handle_t Qwen4Engine::get_or_record_commit_graph(int n_commit, int verify_row) {
    auto& graph = graph_commit_[active_slot_][verify_row][n_commit];
    if (!graph) {
        graph = l0_.begin_record();
        enqueue_commit_body(n_commit, verify_row);
        l0_.end_record(graph);
    }
    return graph;
}

void Qwen4Engine::commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer, int verify_row) {
    check_not_poisoned();
    const HostScope prof(HostPhase::Commit);
    const int max_c = std::min(max_decode_batch_, kMaxSingleVerifyM);
    if (n_commit <= 0 || n_commit > max_c || verify_row < 0 || verify_row + n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_verify n_commit out of range");
    }
    stage_commit_positions(tok_ids, pos0, n_commit);
    if (use_graph_replay_ && !l0_.ts_enabled_ && verify_row < 32 && n_commit <= max_c) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t g = get_or_record_commit_graph(n_commit, verify_row);
        if (defer) {
            l0_.submit_recorded(g);
            commit_stage_seq_[active_slot_] = l0_.defer_last_submission();
        } else {
            l0_.execute_recorded(g);
        }
        return;
    }
    l0_.drain_deferred();
    const auto t0 = std::chrono::steady_clock::now();
    l0_.ts_begin(); // no-op without XE_SERVE_TS_PROFILE=1
    enqueue_commit_body(n_commit, verify_row);
    l0_.sync();
    imm_dirty_ = false;
    ts_dump_commit(n_commit, t0);
}

void Qwen4Engine::ts_dump_commit(int n_commit, std::chrono::steady_clock::time_point t0) {
    if (!l0_.ts_enabled_) return;
    char tag[64];
    std::snprintf(tag, sizeof(tag), "commit n=%d", n_commit);
    l0_.ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Qwen4Engine::enqueue_mtp_body(int M, int bucket, bool from_target_h, bool compute_lm_head, bool compute_topk) {
    step_decode_rows_ = q4_step_decode_rows(/*decode_step=*/true, max_decode_batch_);
    const int H = cfg_.hidden_size;
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)M * sizeof(int));
    if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    l0_.h2d(d_emb_in_,    h_emb_stage_, (size_t)M * H * 2);

    void* h_src = from_target_h ? d_h_pre_mixer_ : d_mtp_h_;
    int grp = cfg_.mtp_grouped_2048 ? 1 : 0;
    l0_.launch(k_mtp_pre_norms_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_emb_in_, h_src, mtp_pre_emb_norm_, mtp_pre_hid_norm_,
               d_mtp_en_, d_mtp_hn_, H, grp, cfg_.rms_norm_eps);
    launch_linear(mtp_fc_emb_, d_mtp_en_, d_mtp_fe_, M);
    launch_linear(mtp_fc_hid_, d_mtp_hn_, d_hc_state_, 4 * M);
    l0_.launch(k_mtp_add_emb_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_mtp_fe_, H);

    void* rs_a = attn_hc_rot_signs(mtp_layer_, M);
    void* xr_a = launch_hc(mtp_layer_.attn_hc, d_hc_state_, nullptr, nullptr, false, d_mixed_, d_hc_inj_, M, false,
                           rs_a ? d_dense_x_rot_ : nullptr, rs_a);
    launch_qsa(mtp_layer_, d_mixed_, d_blk_out_, M, bucket, xr_a);
    void* rs_m = mlp_hc_rot_signs(mtp_layer_, M);
    void* xr_m = launch_hc(mtp_layer_.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M, false,
                           rs_m ? d_moe_x_rot_ : nullptr, rs_m);
    launch_moe(mtp_layer_, d_mixed_, d_blk_out_, M, xr_m != nullptr);
    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_blk_out_, d_hc_inj_, H);
    void* last_hc = static_cast<uint16_t*>(d_hc_state_) + (size_t)(M - 1) * cfg_.hc_dim();
    l0_.d2d(d_mtp_h_, last_hc, cfg_.hc_dim() * 2);

    if (!compute_lm_head) return;

    launch_hc(mtp_mixer_, last_hc, nullptr, nullptr, false, d_mixed_, nullptr, 1);
    enqueue_lm_head(d_mixed_, 1, /*use_shadow_draft=*/true, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, sizeof(int));
}

ze_command_list_handle_t Qwen4Engine::get_or_record_mtp1_graph(int bucket) {
    const int s = active_slot_;
    if (graph_mtp1_[s][bucket] != nullptr) return graph_mtp1_[s][bucket];
    auto cl = l0_.begin_record();
    enqueue_mtp_body(1, bucket, /*from_target_h=*/false, /*compute_lm_head=*/true, /*compute_topk=*/true);
    l0_.end_record(cl);
    graph_mtp1_[s][bucket] = cl;
    return cl;
}

ze_command_list_handle_t Qwen4Engine::get_or_record_mtp0_graph(int M, int bucket) {
    const int s = active_slot_;
    if (graph_mtp0_[s][M][bucket] != nullptr) return graph_mtp0_[s][M][bucket];
    auto cl = l0_.begin_record();
    enqueue_mtp_body(M, bucket, /*from_target_h=*/true, /*compute_lm_head=*/true, /*compute_topk=*/true);
    l0_.end_record(cl);
    graph_mtp0_[s][M][bucket] = cl;
    return cl;
}

void Qwen4Engine::mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                              int* out_next_tok, bool compute_lm_head, bool compute_topk) {
    check_not_poisoned();
    if (!cfg_.has_mtp || M < 1 || M > max_batch_) {
        throw std::runtime_error("mtp_forward invalid state/M");
    }
    active_stage_bank_ = 0;
    if (prefetch_ready_bank_ == 0) prefetch_ready_bank_ = -1; // bank 0 (h_emb_stage_/h_pos_stage_) is overwritten below
    const int H = cfg_.hidden_size;
    const bool use_vis = vision_ctx_.active();
    mrope_step_active_ = use_vis;
    for (int m = 0; m < M; ++m) {
        const uint16_t* src_emb = h_embed_tokens_.data() + (size_t)tok_ids[m] * H;
        if (!vision_ctx_.spans.empty()) {
            int next_pos = positions[m] + 1;
            for (const auto& sp : vision_ctx_.spans) {
                if (next_pos >= sp.prompt_pos && next_pos < sp.prompt_pos + sp.num_tokens && sp.embeds_bf16) {
                    src_emb = sp.embeds_bf16 + (size_t)(next_pos - sp.prompt_pos) * H;
                    break;
                }
            }
        }
        std::memcpy(h_emb_stage_ + (size_t)m * H, src_emb, (size_t)H * 2);
        int mp = positions[m] + cfg_.mtp_pos_shift;
        if (mp < 0 || mp >= max_seq_) throw std::runtime_error("mtp_forward position exceeds max_seq");
        h_pos_stage_[m] = mp;
        if (use_vis) {
            const auto rp = vision_ctx_.rotary_position(mp);
            std::copy(rp.begin(), rp.end(), h_mrope_stage_ + m * 3);
        }
    }
    if (use_vis) mrope_pool_prev_ = vision_ctx_.rotary_position(h_pos_stage_[0] & ~3);
    ensure_slot_kv_capacity(active_slot_, h_pos_stage_[M - 1] + 1);
    int bucket = depth_bucket(h_pos_stage_[M - 1]);
    if (use_graph_replay_ && !mrope_step_active_ && !from_target_h && M == 1 && compute_lm_head) {
        try {
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_mtp1_graph(bucket));
            topk_ready_ = true;
            if (out_next_tok) *out_next_tok = h_out_tok_[0];
            return;
        } catch (...) {
            recover_step_on_error(true);
            throw;
        }
    }
    if (use_graph_replay_ && !mrope_step_active_ && from_target_h && M >= 1 && M <= std::min(max_decode_batch_, 8) && compute_lm_head) {
        try {
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_mtp0_graph(M, bucket));
            topk_ready_ = true;
            if (out_next_tok) *out_next_tok = h_out_tok_[0];
            return;
        } catch (...) {
            recover_step_on_error(true);
            throw;
        }
    }
    try {
        enqueue_mtp_body(M, bucket, from_target_h, compute_lm_head, compute_topk);
        l0_.sync();
    } catch (...) {
        recover_step_on_error(false);
        throw;
    }
    imm_dirty_ = false;
    topk_ready_ = (compute_lm_head && compute_topk);
    if (compute_lm_head && out_next_tok) *out_next_tok = h_out_tok_[0];
}

void Qwen4Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_decode_batch_)
        throw std::runtime_error("read_topk_logits: rows out of range");
    if (K > 64) K = 64;
    if (topk_ready_ && K == 64) {
        std::memcpy(out_val, h_topk_val_, (size_t)rows * 64 * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)rows * 64 * sizeof(int));
        return;
    }
    int nwg = 128, n_cand = nwg * K;
    l0_.launch(k_topk_s1_, (uint32_t)nwg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, nwg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * 64 * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
    l0_.sync();
}

void Qwen4Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    if (tp_size_ != 1) throw std::runtime_error("read_top64_and_mass: the logits are split over TP ranks");
    constexpr int K = GpuTop64Mass::K, num_wg = GpuTop64Mass::kMassWorkGroups;
    read_topk_logits(1, K, out.val, out.idx);  // d_topk_val_/d_topk_idx_ row 0: the mass kernel's max and boundary
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, d_logits_, d_topk_val_, d_mass_part_, cfg_.vocab_size,
               temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_mass_part_, d_mass_, num_wg);
    float mass_out[2];
    l0_.d2h(mass_out, d_mass_, sizeof(mass_out));
    l0_.sync();
    out.mass = mass_out[0];
    out.row_has_nan = mass_out[1] != 0.0f;
}

void Qwen4Engine::read_logits_row(int row, float* dst) {
    enqueue_logits_row(row, dst);
    l0_.sync();
}

void Qwen4Engine::enqueue_logits_row(int row, float* dst) {
    if (row < 0 || row >= max_decode_batch_)
        throw std::runtime_error("read_logits_row: row out of range");
    if (vocab_local_ <= 0)
        throw std::runtime_error("read_logits_row: rank has an empty vocab shard");
    const float* src = static_cast<const float*>(d_logits_) + (size_t)row * (size_t)vocab_local_;
    l0_.d2h(dst, src, (size_t)vocab_local_ * sizeof(float));
}


void Qwen4Engine::setup_tp_peers(const std::vector<void*>& peer_recv_ptrs,
                                 const std::vector<void*>& peer_flag_ptrs,
                                 const std::vector<void*>& peer_mixed_ptrs,
                                 const std::vector<void*>& peer_state_ptrs,
                                 bool use_peer_p2p) {
    tp_peer_p2p_ = use_peer_p2p;
    tp_peer_recv_host_ = peer_recv_ptrs;
    ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t k : {k_tp_ar_small_, k_tp_ar_scatter_, k_tp_barrier_, k_tp_ar_reduce_,
                                 k_tp_rs_scatter_, k_tp_rs_reduce_, k_tp_ag_rows_, k_hc_comb_norm_q8_inj_ar_}) {
        ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(tp)");
    }
    for (ze_kernel_handle_t k : {k_tp_ar_small_rows_, k_tp_quant_i8_, k_tp_dequant_i8_,
                                 k_tp_quant_slice_i8_, k_tp_rs_dequant_sum2_i8_, k_tp_ag_dequant_i8_}) {
        if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(tp_opt)");
    }
    auto env_on = [](const char* name) { const char* v = std::getenv(name); return v != nullptr && std::atoi(v) != 0; };
    tp_p2p_posted_flag_ = env_on("XE_TP_P2P_POSTED_FLAG") ? 1 : 0;
    tp_ar_small_1wg_    = env_on("XE_TP_AR_SMALL_1WG") || k_tp_ar_small_rows_ == nullptr;
    size_t recv_bytes  = (size_t)2 * tp_size_ * tp_slot_stride_ * 2;
    size_t flag_bytes  = (size_t)tp_size_ * sizeof(uint32_t);
    size_t mixed_bytes = (size_t)tp_slot_stride_ * 2;
    size_t state_bytes = (size_t)tp_slot_stride_ * 4 * 2;
    std::vector<uint64_t> rb(tp_size_), fb(tp_size_), mb(tp_size_), sb(tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        rb[r] = reinterpret_cast<uint64_t>(peer_recv_ptrs[r]);
        fb[r] = reinterpret_cast<uint64_t>(peer_flag_ptrs[r]);
        mb[r] = reinterpret_cast<uint64_t>(peer_mixed_ptrs[r]);
        sb[r] = reinterpret_cast<uint64_t>(peer_state_ptrs[r]);
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_mixed_ptrs[r], mixed_bytes),
                 "zeContextMakeMemoryResident(peer_mixed)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_state_ptrs[r], state_bytes),
                 "zeContextMakeMemoryResident(peer_state)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_recv_ptrs[r], recv_bytes),
                 "zeContextMakeMemoryResident(peer_recv)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_flag_ptrs[r], flag_bytes),
                 "zeContextMakeMemoryResident(peer_flags)");
    }
    l0_.h2d(d_tp_peer_bufs_,  rb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_flags_, fb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_mixed_, mb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_state_, sb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.sync();
}

void Qwen4Engine::setup_tp_host(void* h_recv, void* h_flags, void* h_ag, int ag_stride) {
    tp_peer_p2p_  = false;
    h_tp_recv_    = h_recv;
    h_tp_flags_   = h_flags;
    h_tp_ag_      = h_ag;
    tp_ag_stride_ = ag_stride;
    ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t k : {k_hc_comb_norm_q8_inj_ar_host_, k_hc_comb_norm_inj_ar_host_, k_tp_ar_host_small_, k_tp_barrier_host_,
                                 k_tp_ar_host_reduce_, k_tp_rs_host_pipe_, k_tp_ag_host_pipe_, k_tp_quant_i8_, k_tp_dequant_i8_,
                                 k_tp_quant_slice_i8_, k_tp_rs_dequant_sum2_i8_, k_tp_ag_dequant_i8_}) {
        if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(tp_host)");
    }
    l0_.sync();
}

void Qwen4Engine::tp_reduce_scatter_rows(void* buf, int M) {
    const int H = cfg_.hidden_size;
    if (q4_tp_use_int8(tp_prefill_int8_, M)) {
        const int peer = 1 - tp_rank_;
        const int own_r0 = (M * tp_rank_) / 2;
        const int own_r1 = (M * (tp_rank_ + 1)) / 2;
        const int own_elems = (own_r1 - own_r0) * H;
        const int peer_r0 = (M * peer) / 2;
        const int peer_r1 = (M * (peer + 1)) / 2;
        const int peer_elems = (peer_r1 - peer_r0) * H;
        const int slot_byte_stride = 4 * tp_slot_stride_;
        const size_t my_off = (size_t)tp_rank_ * (size_t)tp_slot_stride_ * 2u;
        const size_t peer_off = (size_t)peer * (size_t)tp_slot_stride_ * 2u;
        void* send_base = static_cast<uint8_t*>(tp_peer_p2p_ ? tp_peer_recv_host_[(size_t)peer] : h_tp_recv_) + my_off;
        void* recv_base = static_cast<uint8_t*>(tp_peer_p2p_ ? d_tp_recv_ : h_tp_recv_) + peer_off;
        void* peer_slice = static_cast<uint16_t*>(buf) + (size_t)peer_r0 * (size_t)H;
        void* own_slice = static_cast<uint16_t*>(buf) + (size_t)own_r0 * (size_t)H;
        const uint32_t gx_q = (uint32_t)(((size_t)(peer_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
        l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                   peer_slice, send_base, d_tp_epoch_, d_tp_err_, peer_elems, slot_byte_stride, 0);
        if (tp_peer_p2p_) {
            l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
                       d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        } else {
            l0_.launch(k_tp_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       h_tp_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        }
        const uint32_t gx = (uint32_t)(((size_t)(own_elems >> 3) + 255u) / 256u);
        l0_.launch(k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                   own_slice, recv_base, d_tp_epoch_, d_tp_err_, tp_rank_, own_elems, slot_byte_stride);
        return;
    }
    if (!tp_peer_p2p_) {
        l0_.launch(k_tp_rs_host_pipe_, 16u, 1u, 1u, 256u, 1u, 1u,
                   buf, h_tp_recv_, h_tp_flags_, d_tp_epoch_, d_tp_err_,
                   tp_rank_, tp_size_, M, H, tp_slot_stride_);
        return;
    }
    const int max_rows = (M + tp_size_ - 1) / tp_size_;
    const uint32_t gx = (uint32_t)(((size_t)max_rows * H / 8 + 255) / 256);
    l0_.launch(k_tp_rs_scatter_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, M, H, tp_slot_stride_);
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
               d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
    l0_.launch(k_tp_rs_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, M, H, tp_slot_stride_);
}

void Qwen4Engine::tp_all_gather_rows(void* src, void* peer_table, int M, int row_elems) {
    if (q4_tp_use_int8(tp_prefill_int8_, M)) {
        if (row_elems % kQ4TpInt8Block != 0) {
            throw std::runtime_error("Fail-closed: INT8 TP all-gather requires row_elems % 128 == 0 (got " +
                                     std::to_string(row_elems) + ")");
        }
        const int peer = 1 - tp_rank_;
        const int own_r0 = (M * tp_rank_) / 2;
        const int own_r1 = (M * (tp_rank_ + 1)) / 2;
        const int own_elems = (own_r1 - own_r0) * row_elems;
        const int peer_r0 = (M * peer) / 2;
        const int peer_r1 = (M * (peer + 1)) / 2;
        const int peer_elems = (peer_r1 - peer_r0) * row_elems;
        // P2P: peer owns the entire epoch slot of our d_tp_recv_ (4 * max_batch * H bytes >= wire_bytes(own_rows * 4H)).
        // Host: each rank owns half of an h_tp_ag_ epoch slot (tp_ag_stride_ = 4 * max_batch * H bytes).
        const int slot_byte_stride = tp_peer_p2p_ ? (4 * tp_slot_stride_) : (2 * tp_ag_stride_);
        void* send_base = tp_peer_p2p_
            ? tp_peer_recv_host_[(size_t)peer]
            : static_cast<void*>(static_cast<uint8_t*>(h_tp_ag_) + (size_t)tp_rank_ * (size_t)tp_ag_stride_);
        void* recv_base = tp_peer_p2p_
            ? d_tp_recv_
            : static_cast<void*>(static_cast<uint8_t*>(h_tp_ag_) + (size_t)peer * (size_t)tp_ag_stride_);
        void* own_slice = static_cast<uint16_t*>(src) + (size_t)own_r0 * (size_t)row_elems;
        void* peer_slice = static_cast<uint16_t*>(src) + (size_t)peer_r0 * (size_t)row_elems;
        const uint32_t gx_q = (uint32_t)(((size_t)(own_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
        l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                   own_slice, send_base, d_tp_epoch_, d_tp_err_, own_elems, slot_byte_stride, 1);
        if (tp_peer_p2p_) {
            l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
                       d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        } else {
            l0_.launch(k_tp_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       h_tp_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        }
        const uint32_t gx = (uint32_t)(((size_t)(peer_elems >> 3) + 255u) / 256u);
        l0_.launch(k_tp_ag_dequant_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                   peer_slice, recv_base, d_tp_epoch_, peer_elems, slot_byte_stride);
        return;
    }
    if (!tp_peer_p2p_) {
        l0_.launch(k_tp_ag_host_pipe_, 16u, 1u, 1u, 256u, 1u, 1u,
                   src, h_tp_ag_, h_tp_flags_, d_tp_epoch_, d_tp_err_,
                   tp_rank_, tp_size_, M, row_elems, tp_ag_stride_);
        return;
    }
    const int max_rows = (M + tp_size_ - 1) / tp_size_;
    const uint32_t gx = (uint32_t)(((size_t)max_rows * row_elems / 8 + 255) / 256);
    l0_.launch(k_tp_ag_rows_, gx, 1u, 1u, 256u, 1u, 1u, src, peer_table, tp_rank_, tp_size_, M, row_elems);
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
               d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
}

void Qwen4Engine::set_tp_prefill_int8(bool on) {
    if (on == tp_prefill_int8_) return;
    if (!graph_step_.empty()) {
        throw std::runtime_error("set_tp_prefill_int8: the collective dtype is part of every recorded prefill graph; "
                                 "set it before the first forward");
    }
    if (on) {
        if (tp_size_ != 2) {
            throw std::runtime_error("--tp-collective-dtype int8 requires --tp 2 (got " + std::to_string(tp_size_) + ")");
        }
        if (cfg_.hidden_size % kQ4TpInt8Block != 0) {
            throw std::runtime_error("--tp-collective-dtype int8 requires hidden_size % 128 == 0 (got " +
                                     std::to_string(cfg_.hidden_size) + ")");
        }
        if ((int64_t)tp_slot_stride_ * 4 > INT32_MAX || (int64_t)tp_ag_stride_ * 2 > INT32_MAX) {
            throw std::runtime_error("--tp-collective-dtype int8: TP recv/ag slot byte stride exceeds int32 range");
        }
        if (k_tp_quant_i8_ == nullptr || k_tp_dequant_i8_ == nullptr ||
            k_tp_quant_slice_i8_ == nullptr || k_tp_rs_dequant_sum2_i8_ == nullptr || k_tp_ag_dequant_i8_ == nullptr) {
            throw std::runtime_error("--tp-collective-dtype int8: the qwen4_ops_decode128 kernel pack lacks "
                                     "the INT8 prefill AR/RS/AG kernels; rebuild it with kernels/build_all.sh");
        }
        // The INT8 region (n + n/32 bytes) must fit the BF16 recv slot (2n bytes) it reuses.
        static_assert(q4_tp_int8_wire_bytes(4096) <= q4_tp_bf16_wire_bytes(4096));
    }
    tp_prefill_int8_ = on;
}

void Qwen4Engine::enqueue_tp_allreduce(void* buf, int M) {
    if (tp_size_ <= 1) return;
    int n_elems = M * cfg_.hidden_size;
    if (q4_tp_use_int8(tp_prefill_int8_, M)) {
        // Every rank quantizes its own partial too and all ranks sum the same INT8 bytes in rank order,
        // so the replicated hidden state stays identical across ranks. Slot = GPU epoch, as in the scatter path.
        const uint32_t gx_q = (uint32_t)(((size_t)(n_elems / kQ4TpInt8Block) * 16u + 255u) / 256u);
        l0_.launch(k_tp_quant_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, tp_peer_p2p_ ? d_tp_recv_ : h_tp_recv_, d_tp_epoch_, d_tp_err_,
                   tp_peer_p2p_ ? 0 : 1, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
        if (tp_peer_p2p_) {
            l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
                       d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        } else {
            l0_.launch(k_tp_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       h_tp_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        }
        const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 3) + 255u) / 256u);
        l0_.launch(k_tp_dequant_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                   buf, tp_peer_p2p_ ? d_tp_recv_ : h_tp_recv_, d_tp_epoch_, tp_size_, n_elems, tp_slot_stride_);
        return;
    }
    if (!tp_peer_p2p_) {
        if (M <= 32) {
            l0_.launch(k_tp_ar_host_small_, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                       buf, h_tp_recv_, h_tp_flags_, d_tp_epoch_, d_tp_err_,
                       tp_rank_, tp_size_, cfg_.hidden_size, tp_slot_stride_);
        } else {
            int slot = (++tp_large_slot_) & 1;
            size_t dst_off_bytes = ((size_t)(slot * tp_size_ + tp_rank_)) * (size_t)tp_slot_stride_ * 2u;
            size_t copy_bytes = (size_t)n_elems * 2u;
            void* pdst = static_cast<uint8_t*>(h_tp_recv_) + dst_off_bytes;
            l0_.d2h(pdst, buf, copy_bytes);
            l0_.launch(k_tp_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       h_tp_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
            uint32_t n_vec = (uint32_t)(n_elems >> 3);
            uint32_t gx = (n_vec + 255u) / 256u;
            l0_.launch(k_tp_ar_host_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                       buf, h_tp_recv_, d_tp_epoch_, slot, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
        }
        return;
    }
    if (M <= step_decode_rows_) {
        if (!tp_ar_small_1wg_) {
            // One WG per row (bit-identical to the single-WG kernel): the M rows are pushed and summed in parallel.
            l0_.launch(k_tp_ar_small_rows_, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                       buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                       tp_rank_, tp_size_, cfg_.hidden_size, tp_slot_stride_, tp_p2p_posted_flag_);
        } else {
            l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                       buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                       tp_rank_, tp_size_, n_elems, tp_slot_stride_);
        }
    } else {
        int slot = (++tp_large_slot_) & 1;
        static const bool force_d2d = env_flag_on("XE_TP_D2D");
        static const bool force_sc  = env_flag_on("XE_TP_SCATTER");
        const bool use_sc = force_sc || (!force_d2d && M <= 1024);
        if (use_sc) {
            uint32_t n_vec_s = (uint32_t)(n_elems >> 3);
            uint32_t gx_s = (n_vec_s + 255u) / 256u;
            l0_.launch(k_tp_ar_scatter_, gx_s, 1u, 1u, 256u, 1u, 1u,
                       buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
        } else {
            size_t dst_off_bytes = ((size_t)(slot * tp_size_ + tp_rank_)) * (size_t)tp_slot_stride_ * 2;
            size_t copy_bytes = (size_t)n_elems * 2;
            for (int dst = 0; dst < tp_size_; ++dst) {
                if (dst == tp_rank_) continue;
                void* pdst = static_cast<uint8_t*>(tp_peer_recv_host_[dst]) + dst_off_bytes;
                l0_.d2d(pdst, buf, copy_bytes);
            }
        }
        l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
                   d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        uint32_t n_vec = (uint32_t)(n_elems >> 3);
        uint32_t gx = (n_vec + 255u) / 256u;
        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_epoch_, use_sc ? -1 : slot, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
    }
}

void Qwen4Engine::copy_host_stage_from(const Qwen4Engine& src, int M) {
    check_not_poisoned();
    src.check_not_poisoned();
    const HostScope prof(HostPhase::Gather);
    std::memcpy(h_pos_stage_, src.h_pos_stage_, (size_t)M * sizeof(int));
    std::memcpy(h_emb_stage_, src.h_emb_stage_, (size_t)M * cfg_.hidden_size * 2);
    std::memcpy(h_ple_stage_, src.h_ple_stage_, (size_t)M * cfg_.ple_embed_dim * 2);
    mrope_step_active_ = src.mrope_step_active_;
    if (mrope_step_active_) {
        std::memcpy(h_mrope_stage_, src.h_mrope_stage_, (size_t)M * 3u * sizeof(int));
        mrope_pool_prev_ = src.mrope_pool_prev_;
    }
}

template <class Map> void Qwen4Engine::make_room_for_graph(Map& cache, size_t capacity) {
    if (cache.size() < capacity) return;
    auto oldest = std::min_element(cache.begin(), cache.end(), [](const auto& a, const auto& b) {
        return a.second.last_submission < b.second.last_submission;
    });
    // The replay sequence orders use and tells us when the GPU has retired the list.
    l0_.wait_submission(oldest->second.last_submission);
    l0_.destroy_recorded(oldest->second.commands);
    cache.erase(oldest);
}

void Qwen4Engine::prepare_forward_batch_cl(int M, int bucket, bool compute_lm_head, bool is_verify) {
    check_not_poisoned();
    ue_reset_forward();
    try {
    pending_cl_ = nullptr;
    pending_graph_ = nullptr;
    last_used_recorded_ = false;
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && compute_lm_head && !is_verify && M == 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        pending_cl_ = get_or_record_m1_graph(bucket, /*compute_topk=*/true);
        last_used_recorded_ = true;
        return;
    }
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && compute_lm_head && is_verify && M >= 1 && M <= std::min(max_decode_batch_, kMaxSingleVerifyM)) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        pending_cl_ = get_or_record_verify_graph(M, bucket, /*compute_topk=*/true);
        last_used_recorded_ = true;
        return;
    }
    if (tp_size_ > 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        if (!tp_overlap_ && !l0_.ts_enabled_ && !mrope_step_active_ && (!ue_collect_ || ue_device_count_)) {
            const int stage_bank = (active_stage_bank_ && M > max_decode_batch_) ? 1 : 0;
            const Q4StepGraphKey key{M, active_slot_, bucket, compute_lm_head, is_verify,
                                     step_qsa_shape(M, bucket, /*replayable=*/true, is_verify), stage_bank,
                                     static_cast<uint8_t>(gdn_state_dtype_)};
            auto it = graph_step_.find(key);
            if (it == graph_step_.end()) {
                make_room_for_graph(graph_step_, kStepGraphCacheSize);
                ze_command_list_handle_t cl = l0_.begin_record();
                enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true, /*replayable=*/true);
                l0_.end_record(cl);
                it = graph_step_.emplace(key, CachedGraph{cl, 0}).first;
            }
            pending_cl_ = it->second.commands;
            pending_graph_ = &it->second;
            last_used_recorded_ = true;
            return;
        }
        transient_cl_ = l0_.begin_record();
        enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true);
        l0_.end_record(transient_cl_);
        pending_cl_ = transient_cl_;
        last_used_recorded_ = true;
        return;
    }
    enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true);
    imm_dirty_ = true;
    } catch (...) {
        recover_step_on_error(last_used_recorded_ || transient_cl_ != nullptr);
        throw;
    }
}

void Qwen4Engine::submit_prepared_forward_cl() {
    check_not_poisoned();
    try {
    if (pending_cl_ != nullptr) {
        l0_.submit_recorded(pending_cl_);
        if (pending_graph_ != nullptr) pending_graph_->last_submission = l0_.submit_seq_;
        pending_cl_ = nullptr;
        pending_graph_ = nullptr;
    }
    } catch (...) {
        recover_step_on_error(last_used_recorded_ || transient_cl_ != nullptr);
        throw;
    }
}

void Qwen4Engine::finish_forward_batch_sync(int M, bool compute_lm_head, bool is_verify,
                                            int* out_next_tokens, float* dump_last_logits,
                                            bool group_recovers) {
    check_not_poisoned();
    try {
    if (transient_cl_ != nullptr) {
        l0_.sync_queue();
        l0_.destroy_recorded(transient_cl_);
        transient_cl_ = nullptr;
    } else if (last_used_recorded_) {
        l0_.sync_queue();
    } else {
        l0_.sync();
        imm_dirty_ = false;
    }
    ue_finish_forward(M, is_verify);
    topk_ready_ = compute_lm_head;
    if (compute_lm_head && dump_last_logits != nullptr) {
        int lm_M = is_verify ? M : 1;
        void* last_lg = static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * vocab_local_;
        l0_.d2h(ensure_logits_d2h_stage((size_t)vocab_local_), last_lg, (size_t)vocab_local_ * sizeof(float));
        l0_.sync();
        std::memcpy(dump_last_logits + vocab_start_, logits_d2h_stage_.get(), (size_t)vocab_local_ * sizeof(float));
    }
    if (compute_lm_head && out_next_tokens != nullptr && tp_size_ == 1) {
        int lm_M = is_verify ? M : 1;
        for (int i = 0; i < lm_M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
    } catch (...) {
        if (!group_recovers) recover_step_on_error(last_used_recorded_ || transient_cl_ != nullptr);
        throw;
    }
}

void Qwen4Engine::submit_commit_async(int n_commit, int verify_row) {
    check_not_poisoned();
    const int max_c = std::min(max_decode_batch_, kMaxSingleVerifyM);
    if (use_graph_replay_ && !l0_.ts_enabled_ &&
        verify_row >= 0 && verify_row < 32 && n_commit >= 1 && n_commit <= max_c) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.submit_recorded(get_or_record_commit_graph(n_commit, verify_row));
        last_commit_recorded_ = true;
    } else {
        l0_.drain_deferred();
        enqueue_commit_body(n_commit, verify_row);
        imm_dirty_ = true;
        last_commit_recorded_ = false;
    }
}

void Qwen4Engine::finish_commit_sync() {
    check_not_poisoned();
    if (last_commit_recorded_) l0_.sync_queue();
    else { l0_.sync(); imm_dirty_ = false; }
}

uint32_t Qwen4Engine::read_tp_err() const {
    if (!d_tp_err_) return 0u;
    return *static_cast<const volatile uint32_t*>(d_tp_err_);
}

void Qwen4Engine::reset_tp_sync_state() {
    if (tp_size_ <= 1) return;
    l0_.sync_queue();
    l0_.sync();
    imm_dirty_ = false;
    if (d_tp_flags_) l0_.memset_zero(d_tp_flags_, (size_t)tp_size_ * sizeof(uint32_t));
    if (d_tp_epoch_) l0_.memset_zero(d_tp_epoch_, kTpEpochBytes);
    if (d_hc_cnt_)   l0_.memset_zero(d_hc_cnt_, ((size_t)cfg_.hc_lowrank / 16 + (size_t)cfg_.hidden_size / 128) * sizeof(uint32_t));
    if (d_router_cnt_) l0_.memset_zero(d_router_cnt_, 64);
    if (d_moe_gu_cnt_) l0_.memset_zero(d_moe_gu_cnt_, d_moe_gu_cnt_bytes_);
    if (d_tp_err_)   std::memset(d_tp_err_, 0, 64);
    tp_large_slot_ = 0;
    l0_.sync();
}

// =========================================================================
// Qwen4TPGroup Implementation
// =========================================================================
Qwen4TPGroup::Qwen4TPGroup(const std::vector<int>& device_indices,
                           bool force_spirv,
                           const std::string& kernel_dir,
                           const std::string& model_dir,
                           const std::string& ngram_path,
                           int max_seq,
                           int max_batch,
                           Q4KvQuant kv_quant,
                           bool kv_unified,
                           size_t kv_pool_bytes,
                           int max_decode_batch)
    : tp_size_((int)device_indices.size()), max_seq_(max_seq), max_decode_batch_(std::clamp(max_decode_batch, 8, 32)) {
    if (tp_size_ < 1) throw std::runtime_error("Qwen4TPGroup requires >= 1 device");
    try {
        l0s_.resize(tp_size_);
        for (int r = 0; r < tp_size_; ++r) {
            ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s_[0]->context_;
            l0s_[r] = std::make_unique<L0Runtime>(device_indices[r], shared_ctx);
            if (force_spirv) l0s_[r]->force_spirv_ = true;
        }
        peer_p2p_ = true;
        for (int i = 0; i < tp_size_; ++i) {
            for (int j = 0; j < tp_size_; ++j) {
                if (i != j && !L0Runtime::can_access_peer(*l0s_[i], *l0s_[j])) {
                    peer_p2p_ = false;
                }
            }
        }
        if (const char* np = std::getenv("XE_TP_NO_P2P")) {
            if (np[0] != '\0' && std::strcmp(np, "0") != 0) peer_p2p_ = false;
        }
        std::fprintf(stderr, "[Qwen4-TP%d] Shared L0 context initialized across %d GPUs (path=%s)\n",
                     tp_size_, tp_size_,
                     peer_p2p_ ? "direct P2P VRAM" : "GPU-direct Host USM WC (zero CPU sync, non-P2P)");

        SafetensorsStore shared_st;
        shared_st.open_dir(model_dir);

        ranks_.resize(tp_size_);
        std::exception_ptr load_err = nullptr;
        std::mutex err_mu;
        std::vector<std::jthread> loaders;
        for (int r = 0; r < tp_size_; ++r) {
            loaders.emplace_back([&, r]() {
                try {
                    ranks_[r] = std::make_unique<Qwen4Engine>(
                        *l0s_[r], kernel_dir, model_dir, ngram_path, max_seq, max_batch, r, tp_size_, &shared_st,
                        xe2::MoeCacheOptions{}, Q4KvLayout::symmetric(kv_quant), 0, -1, kv_unified, kv_pool_bytes, max_decode_batch_);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!load_err) load_err = std::current_exception();
                }
            });
        }
        for (auto& th : loaders) th.join();
        if (load_err) std::rethrow_exception(load_err);

        if (tp_size_ > 1) {
            Qwen4Engine& root = *ranks_[0];
            if (!root.h_emb_stage_ || !root.h_ple_stage_ || !root.h_pos_stage_ || !root.h_mrope_stage_) {
                throw std::runtime_error("Fail-closed: TP rank 0 host staging was not allocated");
            }
            for (int r = 1; r < tp_size_; ++r) {
                Qwen4Engine& peer = *ranks_[r];
                peer.h_emb_stage_ = root.h_emb_stage_;
                peer.h_ple_stage_ = root.h_ple_stage_;
                peer.h_pos_stage_ = root.h_pos_stage_;
                peer.h_mrope_stage_ = root.h_mrope_stage_;
                peer.h_emb_prefetch_ = root.h_emb_prefetch_;
                peer.h_ple_prefetch_ = root.h_ple_prefetch_;
                peer.h_pos_prefetch_ = root.h_pos_prefetch_;
            }
        }

        cfg_ = ranks_[0]->cfg_;
        max_decode_batch_ = ranks_[0]->max_decode_batch_;
        if (tp_size_ > 1) {
            if (peer_p2p_) {
                std::vector<void*> rbufs(tp_size_), fbufs(tp_size_), mbufs(tp_size_), sbufs(tp_size_);
                for (int r = 0; r < tp_size_; ++r) {
                    rbufs[r] = ranks_[r]->d_tp_recv_;
                    fbufs[r] = ranks_[r]->d_tp_flags_;
                    mbufs[r] = ranks_[r]->d_mixed_;
                    sbufs[r] = ranks_[r]->d_hc_state_;
                }
                for (int r = 0; r < tp_size_; ++r) {
                    ranks_[r]->setup_tp_peers(rbufs, fbufs, mbufs, sbufs, true);
                }
            } else {
                const int slot_stride = ranks_[0]->tp_slot_stride_;
                tp_ag_stride_ = ranks_[0]->max_batch_ * cfg_.hc_dim();
                const size_t recv_bytes = (size_t)2 * (size_t)tp_size_ * (size_t)slot_stride * 2u;
                h_tp_flags_bytes_       = (size_t)tp_size_ * 64u * 32u * sizeof(uint32_t);
                const size_t ag_bytes   = (size_t)2 * (size_t)tp_ag_stride_ * 2u;
                h_tp_recv_  = l0s_[0]->alloc_host_wc(recv_bytes, 64);
                h_tp_flags_ = l0s_[0]->alloc_host_wc(h_tp_flags_bytes_, 64);
                h_tp_ag_    = l0s_[0]->alloc_host_wc(ag_bytes, 64);
                std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
                std::fprintf(stderr, "[Qwen4-TP%d] Allocated shared Host USM WC buffers: recv=%.1f MiB, ag=%.1f MiB, flags=%zu KiB\n",
                             tp_size_, recv_bytes / 1048576.0, ag_bytes / 1048576.0, h_tp_flags_bytes_ / 1024u);
                for (int r = 0; r < tp_size_; ++r) {
                    ranks_[r]->setup_tp_host(h_tp_recv_, h_tp_flags_, h_tp_ag_, tp_ag_stride_);
                }
            }
        }
        const char* ov_env = std::getenv("XE_TP_OVERLAP");
        const char* full_ov_env = std::getenv("XE_TP_FULL_OVERLAP");
        const bool explicit_overlap = (ov_env != nullptr && ov_env[0] != '\0');
        const bool explicit_full_overlap = (full_ov_env != nullptr && full_ov_env[0] != '\0');
        bool want_overlap = explicit_overlap ? env_switch("XE_TP_OVERLAP", false) : !env_flag_on("XE_NO_TP_SP");
        bool want_full_overlap = explicit_full_overlap ? env_switch("XE_TP_FULL_OVERLAP", false) : want_overlap;
        if (explicit_full_overlap && want_full_overlap && !want_overlap) {
            throw std::runtime_error("Fail-closed: XE_TP_FULL_OVERLAP=1 requires XE_TP_OVERLAP=1");
        }
        if (want_overlap) {
            tp_overlap_serial_ = env_switch("XE_TP_NO_OVERLAP", false);
            if (tp_size_ != 2 || ranks_[0]->max_batch_ < 4096) {
                if (explicit_overlap) {
                    throw std::runtime_error("Fail-closed: XE_TP_OVERLAP=1 requires --tp 2 and --prefill-chunk >= 4096");
                }
                want_overlap = false;
                want_full_overlap = false;
            }
        }
        if (want_overlap && want_full_overlap) {
            bool all_hc_ok = true;
            for (int r = 0; r < tp_size_ && all_hc_ok; ++r) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const auto& lw = ranks_[r]->layers_[(size_t)l];
                    if (!q4tp_overlap_hc_eligible(*ranks_[r], lw.attn_hc) ||
                        !q4tp_overlap_hc_eligible(*ranks_[r], lw.mlp_hc)) {
                        all_hc_ok = false;
                        break;
                    }
                }
            }
            if (!all_hc_ok) {
                if (explicit_full_overlap) {
                    throw std::runtime_error("Fail-closed: XE_TP_FULL_OVERLAP=1 requires W8A16 row-INT8 attention and MLP Hyper-Connections on every layer");
                }
                want_full_overlap = false;
                if (!explicit_overlap) {
                    want_overlap = false;
                }
            }
        }
        if (want_overlap) {
            const uint32_t n_events = want_full_overlap
                ? (uint32_t)(q4_pipe_events * (2 * cfg_.num_layers + 2))
                : (uint32_t)(11 * 2 * cfg_.num_layers);
            bool bcs_ok = true;
            for (int r = 0; r < tp_size_; ++r) {
                if (!ranks_[r]->l0_.init_copy_engine(n_events, true)) {
                    if (explicit_overlap) {
                        throw std::runtime_error("Fail-closed: XE_TP_OVERLAP=1 needs a dedicated cross-device copy engine and event pool on every rank");
                    }
                    bcs_ok = false;
                    break;
                }
            }
            if (bcs_ok) {
                for (int r = 0; r < tp_size_; ++r) {
                    ranks_[r]->k_tp_sum2_ = ranks_[r]->l0_.get_kernel(ranks_[r]->mod_q4_128_, "qwen4_tp_sum2_bf16");
                }
                tp_overlap_enabled_ = true;
                tp_full_overlap_ = want_full_overlap;
                if (want_full_overlap) {
                    std::fprintf(stderr,
                                 "[Qwen4-TP2] full-layer %s BCS/CCS pipeline enabled (%u cross-device events/rank; M=4096..8192 step 1024, half=M/2, quarter=M/4)\n",
                                 tp_overlap_serial_ ? "serialized" : "overlapped", n_events);
                } else {
                    std::fprintf(stderr, "[Qwen4-TP2] HC microbatch RS/AG %s BCS plan enabled (%u cross-device events/rank)\n",
                                 tp_overlap_serial_ ? "serialized" : "overlapped", n_events);
                }
            }
        }
        h_merged_topk_val_.resize((size_t)ranks_[0]->max_decode_batch_ * 64);
        h_merged_topk_idx_.resize((size_t)ranks_[0]->max_decode_batch_ * 64);
    } catch (...) {
        teardown();
        throw;
    }
}

Qwen4TPGroup::~Qwen4TPGroup() {
    teardown();
}

void Qwen4TPGroup::teardown() noexcept {
    // Group teardown decision: confirm EVERY rank drained before destroying ANY peer-visible allocation or shared context.
    bool all_drained = true;
    for (auto& rk : ranks_) {
        if (rk && rk->fatal_dma_fault_) all_drained = false;
    }
    for (auto& rt : l0s_) {
        if (rt && !rt->try_drain_for_teardown()) all_drained = false;
    }
    if (!all_drained) {
        for (auto& rk : ranks_) {
            if (rk) rk->poison_for_teardown();
        }
        for (auto& rt : l0s_) {
            if (rt) rt->dma_fault_poisoned_ = true;
        }
    }
    ranks_.clear();
    for (int r = (int)l0s_.size() - 1; r >= 0; --r) {
        l0s_[r].reset();
    }
    l0s_.clear();
}

void Qwen4TPGroup::attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth) {
    if (loop_depth <= 1) return;
    for (auto& rk : ranks_) rk->attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
}

void Qwen4TPGroup::set_tp_prefill_int8(bool on) {
    for (auto& r : ranks_) r->set_tp_prefill_int8(on);
}

void Qwen4TPGroup::set_use_graph_replay(bool v) {
    use_graph_replay_ = v;
    for (auto& rk : ranks_) rk->use_graph_replay_ = v;
}

void Qwen4TPGroup::warmup_graphs(int max_verify_m, bool include_topk) {
    if (!use_graph_replay_) return;
    if (env_flag_on("XE_NO_WARMUP_GRAPHS")) return;
    std::vector<std::thread> threads;
    threads.reserve(ranks_.size());
    for (auto& rk : ranks_) {
        threads.emplace_back([&rk, max_verify_m, include_topk]() {
            rk->warmup_graphs(max_verify_m, include_topk);
        });
    }
    for (auto& th : threads) th.join();
}

#ifdef XE_SERVE_FAULT_INJECT
// Test-only fault injection for TP=2 overlap prefill steps (compiled only with -DXE_SERVE_FAULT_INJECT=ON).
// XE_FAULT_TP_OVERLAP_STEP=N picks the Nth overlap step of the process (1-based). XE_FAULT_TP_OVERLAP selects:
//   err   - after the step drains, write a barrier-timeout code into rank 1's error word (what check_tp_errors
//           sees after a real peer-barrier timeout once the step has completed);
//   stall - while the step is in flight, push rank 0's barrier epoch far ahead so its next peer barrier spins
//           until the in-kernel timeout and reports err=1 itself.
void Qwen4TPGroup::tp_fault_inject_overlap(bool after_drain) {
    static const int target = [] {
        const char* v = std::getenv("XE_FAULT_TP_OVERLAP_STEP");
        return v ? std::atoi(v) : 0;
    }();
    static const std::string mode = [] {
        const char* v = std::getenv("XE_FAULT_TP_OVERLAP");
        return std::string(v ? v : "");
    }();
    static int step = 0;
    if (target <= 0 || mode.empty()) return;
    if (!after_drain) ++step;
    if (step != target) return;
    if (mode == "err" && after_drain) {
        if (!ranks_[1]->d_tp_err_) return;
        *static_cast<volatile uint32_t*>(ranks_[1]->d_tp_err_) = 77u;
        std::fprintf(stderr, "[fault-inject] TP overlap step %d: wrote err=77 to rank 1 after drain\n", step);
    } else if (mode == "stall" && !after_drain) {
        // Read-modify-write rank 0's epoch word on its own queue order: copy out, bump, copy back.
        uint32_t ep = 0;
        ranks_[0]->l0_.sync();
        ranks_[0]->l0_.d2h(&ep, ranks_[0]->d_tp_epoch_, sizeof(ep));
        ranks_[0]->l0_.sync();
        ep += (1u << 20);
        ranks_[0]->l0_.h2d(ranks_[0]->d_tp_epoch_, &ep, sizeof(ep));
        ranks_[0]->l0_.sync();
        std::fprintf(stderr, "[fault-inject] TP overlap step %d: rank 0 epoch pushed to %u\n", step, ep);
    }
}
#endif

void Qwen4TPGroup::check_tp_errors() {
    if (tp_size_ <= 1) return;
    int bad_rank = -1;
    uint32_t bad_code = 0;
    for (int r = 0; r < tp_size_; ++r) {
        uint32_t e = ranks_[r]->read_tp_err();
        if (e != 0u) { bad_rank = r; bad_code = e; break; }
    }
    if (bad_rank >= 0) {
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->reset_tp_sync_state();
        if (h_tp_flags_ && h_tp_flags_bytes_ > 0) std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
        const char* what = bad_code == kQ4TpErrInt8NonFinite ? "non-finite INT8 prefill collective input"
                                                             : "TP peer barrier timeout";
        throw std::runtime_error(std::string("Fail-closed: ") + what + " on rank " +
                                 std::to_string(bad_rank) + " (err=" + std::to_string(bad_code) +
                                 "); TP sync state reset");
    }
}

void Qwen4TPGroup::set_vision_context(const Qwen4VisionContext& ctx) {
    ranks_[0]->set_vision_context(ctx);
    for (int r = 1; r < tp_size_; ++r) {
        Qwen4VisionContext peer_ctx;
        peer_ctx.mrope_delta = ctx.mrope_delta;
        peer_ctx.rotary_tail = ctx.decode_tail();
        ranks_[(size_t)r]->set_vision_context(peer_ctx);
    }
}

void Qwen4TPGroup::clear_vision_context() {
    for (auto& rk : ranks_) rk->clear_vision_context();
}

void Qwen4TPGroup::reset_state() {
    flush_async_prefix_entry();
    for (auto& rk : ranks_) rk->reset_state();
}

size_t Qwen4TPGroup::prefix_snapshot_bytes(int len, bool include_mtp) const {
    size_t bytes = (size_t)len * sizeof(int32_t);
    for (const auto& rank : ranks_) bytes += rank->rank_snapshot_bytes(len, include_mtp);
    return bytes;
}

std::shared_ptr<Q4PrefixEntry> Qwen4TPGroup::capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp) {
    auto entry = std::make_shared<Q4PrefixEntry>();
    entry->tokens = tokens;
    entry->has_mtp = (include_mtp && cfg_.has_mtp);
    entry->gdn_state_dtype = gdn_state_dtype();
    entry->ranks.resize((size_t)tp_size_);
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs((size_t)tp_size_);
    ths.reserve((size_t)tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        ths.emplace_back([&, r]() {
            try {
                entry->ranks[(size_t)r] = ranks_[(size_t)r]->capture_rank_snapshot((int)tokens.size(), include_mtp && (r == 0));
            } catch (...) {
                errs[(size_t)r] = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    entry->recompute_bytes();
    return entry;
}

void Qwen4TPGroup::restore_prefix_entry(const Q4PrefixEntry& entry) {
    flush_async_prefix_entry();
    if (entry.gdn_state_dtype != gdn_state_dtype()) {
        throw std::runtime_error(
            std::string("Fail-closed: Qwen4TPGroup::restore_prefix_entry GDN S_state dtype mismatch (entry=") +
            gdn_sstate_dtype_name(entry.gdn_state_dtype) + ", engine=" +
            gdn_sstate_dtype_name(gdn_state_dtype()) + ")");
    }
    if ((int)entry.ranks.size() != tp_size_) {
        throw std::runtime_error("Qwen4TPGroup::restore_prefix_entry: rank count mismatch");
    }
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[(size_t)r]->ensure_slot_kv_capacity(ranks_[(size_t)r]->active_slot_, (int)entry.tokens.size());
    }
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs((size_t)tp_size_);
    ths.reserve((size_t)tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        ths.emplace_back([&, r]() {
            try {
                ranks_[(size_t)r]->restore_rank_snapshot(entry.ranks[(size_t)r], entry.tokens);
            } catch (...) {
                errs[(size_t)r] = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    last_was_mtp_ = false;
}

std::shared_ptr<Q4PrefixEntry> Qwen4TPGroup::capture_prefix_prefix(const std::vector<int32_t>& prompt, int len,
                                                                    bool include_mtp) {
    if (len <= 0 || len >= (int)prompt.size()) {
        throw std::runtime_error("capture_prefix_prefix: len must be a strict prefix length");
    }
    return capture_prefix_entry(std::vector<int32_t>(prompt.begin(), prompt.begin() + len), include_mtp);
}

void Qwen4TPGroup::enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                              int split_len, std::vector<Qwen4ImageKey> images) {
    flush_async_prefix_entry();
    const int len = (int)tokens.size();
    if (len <= 0 || len > max_seq_) return;
    bool all_ok = true;
    for (int r = 0; r < tp_size_; ++r) {
        if (!ranks_[(size_t)r]->begin_async_rank_snapshot(len, include_mtp && (r == 0))) {
            all_ok = false;
            break;
        }
    }
    if (all_ok) {
        pending_group_snap_.active = true;
        pending_group_snap_.cache = &cache;
        pending_group_snap_.tokens = std::move(tokens);
        pending_group_snap_.include_mtp = (include_mtp && cfg_.has_mtp);
        pending_group_snap_.split_len = split_len;
        pending_group_snap_.images = std::move(images);
        return;
    }
    for (int r = 0; r < tp_size_; ++r) ranks_[(size_t)r]->cancel_async_rank_snapshot();
    auto entry = capture_prefix_entry(tokens, include_mtp);
    entry->split_len = split_len;
    entry->images = std::move(images);
    cache.put(std::move(entry));
}

void Qwen4TPGroup::flush_async_prefix_entry() {
    if (!pending_group_snap_.active) return;
    auto st = std::move(pending_group_snap_);
    pending_group_snap_ = {};
    try {
        auto entry = std::make_shared<Q4PrefixEntry>();
        entry->tokens = std::move(st.tokens);
        entry->has_mtp = st.include_mtp;
        entry->gdn_state_dtype = gdn_state_dtype();
        entry->split_len = st.split_len;
        entry->images = std::move(st.images);
        entry->ranks.resize((size_t)tp_size_);
        std::vector<std::thread> ths;
        std::vector<std::exception_ptr> errs((size_t)tp_size_);
        ths.reserve((size_t)tp_size_);
        for (int r = 0; r < tp_size_; ++r) {
            ths.emplace_back([&, r]() {
                try { entry->ranks[(size_t)r] = ranks_[(size_t)r]->finish_async_rank_snapshot(); }
                catch (...) { errs[(size_t)r] = std::current_exception(); }
            });
        }
        for (auto& t : ths) t.join();
        for (auto& e : errs) if (e) std::rethrow_exception(e);
        entry->recompute_bytes();
        if (st.cache) st.cache->put(std::move(entry));
    } catch (...) {
        for (int r = 0; r < tp_size_; ++r) ranks_[(size_t)r]->cancel_async_rank_snapshot();
    }
}

void Qwen4TPGroup::forward_batch(const int* tok_ids, const int* positions, int M,
                                 int* out_next_tokens, bool compute_lm_head,
                                 float* dump_last_logits, bool is_verify, bool compute_topk) {
    last_was_mtp_ = false;
    if (tp_size_ == 1) {
        ranks_[0]->forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, is_verify,
                                 compute_topk);
        return;
    }
    const Qwen4Engine::PrefillPrefetchHint hint = ranks_[0]->next_prefill_hint_;
    ranks_[0]->next_prefill_hint_ = {};
    if (M <= 0 || M > ranks_[0]->max_batch_) {
        throw std::runtime_error("Qwen4TPGroup::forward_batch M out of range");
    }
    // Fail-closed across ALL ranks before writing the shared host staging buffer.
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->check_not_poisoned();
    }
    if (is_verify && M > std::min(max_decode_batch_, Qwen4Engine::kMaxSingleVerifyM)) {
        throw std::runtime_error("Fail-closed: TP single-slot verify M=" + std::to_string(M) +
                                 " exceeds max single-slot verify batch " +
                                 std::to_string(std::min(max_decode_batch_, Qwen4Engine::kMaxSingleVerifyM)));
    }
    // tp_size_ > 1 ignores compute_topk: the argmax below comes from the per-rank top-64 lists.
    // Gather host PLE + embeddings once on rank 0; every rank aliases the same pinned stage.
    ranks_[0]->gather_host_inputs(tok_ids, positions[0], M, /*commit_hist=*/!is_verify);
    for (int r = 1; r < tp_size_; ++r) {
        ranks_[r]->active_stage_bank_ = ranks_[0]->active_stage_bank_;
        ranks_[r]->mrope_step_active_ = ranks_[0]->mrope_step_active_;
        ranks_[r]->mrope_pool_prev_ = ranks_[0]->mrope_pool_prev_;
    }
    int pos_max = positions[M - 1];
    for (int r = 0; r < tp_size_; ++r) ranks_[r]->ensure_slot_kv_capacity(ranks_[r]->active_slot_, pos_max + 1);
    int bucket  = ranks_[0]->depth_bucket(pos_max);

    auto t_ts0 = std::chrono::steady_clock::now();
    if (ranks_[0]->l0_.ts_enabled_) ranks_[0]->l0_.ts_begin();
    std::unique_ptr<Q4TPOverlap> overlap_plan;
    const bool overlap_base = tp_overlap_enabled_ && tp_size_ == 2 &&
                              M >= 4096 && !is_verify &&
                              !ranks_[0]->loop_.enabled && !env_flag_on("XE_NO_TP_SP");
    const bool full_shape = M <= 8192 && (M % 1024) == 0 && !ranks_[0]->mrope_step_active_;
    const bool use_full_overlap = overlap_base && tp_full_overlap_ && full_shape;
    const bool use_overlap = overlap_base && (tp_full_overlap_ ? use_full_overlap : (M % 4096) == 0);
    if (use_overlap) {
        overlap_plan = std::make_unique<Q4TPOverlap>(ranks_[0].get(), ranks_[1].get(), M, tp_overlap_serial_, use_full_overlap);
        ranks_[0]->tp_overlap_ = overlap_plan.get();
        ranks_[1]->tp_overlap_ = overlap_plan.get();
    }
    auto clear_overlap_ptrs = [&]() {
        if (!overlap_plan) return;
        ranks_[0]->tp_overlap_ = nullptr;
        ranks_[1]->tp_overlap_ = nullptr;
    };
    bool overlap_submitting = false;
    try {
        // 2. Phase 1: record/prepare CLs on ALL ranks BEFORE submitting any rank (P1-2: zero barrier spin during recording!)
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r]->prepare_forward_batch_cl(M, bucket, compute_lm_head, is_verify);
        }
        if (overlap_plan) overlap_plan->validate();
        clear_overlap_ptrs();
        if (overlap_plan) {
#ifdef XE_SERVE_FAULT_INJECT
            tp_fault_inject_overlap(/*after_drain=*/false);
#endif
            for (int r = 0; r < tp_size_; ++r) {
                ze_command_list_handle_t cl = ranks_[r]->pending_cl_;
                if (!cl) throw std::runtime_error("Fail-closed: TP overlap rank prepared no command list");
                ranks_[r]->pending_cl_ = nullptr;
                overlap_submitting = true;
                ranks_[r]->l0_.submit_recorded(cl);
            }
            overlap_plan->issue();
        } else {
            // Phase 2: submit ALL ranks back-to-back asynchronously!
            for (int r = 0; r < tp_size_; ++r) {
                ranks_[r]->submit_prepared_forward_cl();
            }
        }
        ranks_[0]->prefetch_next_chunk(hint, M, is_verify, compute_lm_head);
        // 3. Synchronize all ranks and fail-closed on any TP barrier timeout (P0-2)
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r]->finish_forward_batch_sync(M, compute_lm_head, is_verify, nullptr, dump_last_logits, overlap_plan != nullptr);
        }
        if (overlap_plan) {
            for (int r = 0; r < tp_size_; ++r) ranks_[r]->l0_.sync_bcs();
            overlap_plan->reset_events();
            // Every queue, copy engine and event is drained: an error from here on (a TP barrier timeout) gets the
            // per-rank recovery of a non-overlap step, not a teardown of the whole group.
            overlap_submitting = false;
#ifdef XE_SERVE_FAULT_INJECT
            tp_fault_inject_overlap(/*after_drain=*/true);
#endif
        }
        check_tp_errors();
        if (overlap_plan && overlap_plan->full && !tp_full_reported_) {
            std::fprintf(stderr, "[Qwen4-TP2] full-layer prefill executed: M=%d half=%d mode=%s\n",
                         M, M / 2, tp_overlap_serial_ ? "serial" : "overlap");
            tp_full_reported_ = true;
        }
    } catch (...) {
        clear_overlap_ptrs();
        if (overlap_submitting) {
            overlap_plan->signal_events_host();
            for (int r = 0; r < tp_size_; ++r) {
                ranks_[r]->poison_for_teardown();
                if (ranks_[r]->l0_.queue_) (void)zeCommandQueueSynchronize(ranks_[r]->l0_.queue_, 1000000000ULL);
                if (ranks_[r]->l0_.copy_cl_) (void)zeCommandListHostSynchronize(ranks_[r]->l0_.copy_cl_, 1000000000ULL);
            }
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                ranks_[r]->recover_step_on_error(true);
            }
        }
        throw;
    }
    if (ranks_[0]->l0_.ts_enabled_) {
        double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "TP%d M=%d pos0=%d bkt=%d ver=%d", tp_size_, M, positions[0], bucket, is_verify ? 1 : 0);
        ranks_[0]->l0_.ts_dump(tag, wms);
    }
    if (!compute_lm_head) return;

    // 4. Merge N x 64 local top-K logits on host -> exact global top-64 AND exact global argmax!
    merge_rank_topk(is_verify ? M : 1, out_next_tokens);
}

void Qwen4TPGroup::merge_rank_topk(int rows, int* out_next_tokens) {
    const HostScope prof(HostPhase::TopkMerge);
    std::vector<Topk64Shard> shards;
    shards.reserve((size_t)tp_size_);
    for (const auto& rk : ranks_) shards.push_back({rk->h_topk_val_, rk->h_topk_idx_, rk->vocab_start_});
    merge_topk64(shards, rows, h_merged_topk_val_.data(), h_merged_topk_idx_.data(), out_next_tokens);
}

void Qwen4TPGroup::commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer, int verify_row) {
    if (tp_size_ == 1) {
        ranks_[0]->commit_verify(tok_ids, pos0, n_commit, defer, verify_row);
        return;
    }
    const int max_c = std::min(max_decode_batch_, Qwen4Engine::kMaxSingleVerifyM);
    if (n_commit <= 0 || n_commit > max_c || verify_row < 0 || verify_row + n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_verify n_commit out of range");
    }
    const HostScope prof(HostPhase::Commit);
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->stage_commit_positions(tok_ids, pos0, n_commit);
    }
    const auto t0 = std::chrono::steady_clock::now();
    ranks_[0]->l0_.ts_begin(); // rank 0 only; no-op without XE_SERVE_TS_PROFILE=1
    for (int r = 0; r < tp_size_; ++r) ranks_[r]->submit_commit_async(n_commit, verify_row);
    for (int r = 0; r < tp_size_; ++r) {
        Qwen4Engine& rk = *ranks_[r];
        if (defer && rk.last_commit_recorded_) rk.commit_stage_seq_[rk.active_slot_] = rk.l0_.defer_last_submission();
        else rk.finish_commit_sync();
    }
    ranks_[0]->ts_dump_commit(n_commit, t0);
}

void Qwen4TPGroup::mtp_forward(const int* tok_ids, const int* positions, int M,
                               bool from_target_h, int* out_next_token,
                               bool compute_lm_head, bool compute_topk) {
    // Runs locally on Rank 0 with ZERO cross-GPU exchanges!
    last_was_mtp_ = true;
    ranks_[0]->mtp_forward(tok_ids, positions, M, from_target_h, out_next_token, compute_lm_head, compute_topk);
}

void Qwen4TPGroup::read_topk_logits(int M, int K, float* out_vals, int* out_idxs) {
    if (tp_size_ == 1 || last_was_mtp_) {
        ranks_[0]->read_topk_logits(M, K, out_vals, out_idxs);
        return;
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(out_vals + (size_t)m * K, h_merged_topk_val_.data() + (size_t)m * 64, (size_t)K * sizeof(float));
        std::memcpy(out_idxs + (size_t)m * K, h_merged_topk_idx_.data() + (size_t)m * 64, (size_t)K * sizeof(int));
    }
}

void Qwen4TPGroup::read_all_logits(float* dst, int rows) {
    if (tp_size_ == 1 || last_was_mtp_) {
        ranks_[0]->read_all_logits(dst, rows);
        return;
    }
    const int V = cfg_.vocab_size;
    // Every stage exists before the first copy is queued, then all ranks copy side by side.
    for (auto& rk : ranks_) rk->ensure_logits_d2h_stage((size_t)rows * rk->vocab_local_);
    for (auto& rk : ranks_) {
        rk->l0_.d2h(rk->logits_d2h_stage_.get(), rk->d_logits_, (size_t)rows * rk->vocab_local_ * sizeof(float));
    }
    for (auto& rk : ranks_) rk->l0_.sync();
    for (auto& rk : ranks_) {
        const int vs = rk->vocab_start_, vl = rk->vocab_local_;
        for (int m = 0; m < rows; ++m) {
            std::memcpy(dst + (size_t)m * V + vs, rk->logits_d2h_stage_.get() + (size_t)m * vl, (size_t)vl * sizeof(float));
        }
    }
}

void Qwen4TPGroup::read_logits_row(int row, float* dst) {
    // Rows of the MTP draft head live on rank 0 and are full-vocab strided (same rule as read_all_logits).
    if (last_was_mtp_) {
        std::vector<float> tmp((size_t)(row + 1) * cfg_.vocab_size);
        read_all_logits(tmp.data(), row + 1);
        std::memcpy(dst, tmp.data() + (size_t)row * cfg_.vocab_size, (size_t)cfg_.vocab_size * sizeof(float));
        return;
    }
    if (tp_size_ == 1) {
        ranks_[0]->read_logits_row(row, dst);
        return;
    }
    for (auto& rk : ranks_) rk->enqueue_logits_row(row, dst + rk->vocab_start_);
    for (auto& rk : ranks_) rk->l0_.sync();
}


// =========================================================================
// Multi-Slot Continuous Batching Pool (--max-concurrent C, TP=1 and --tp N)
// =========================================================================
void Qwen4Engine::init_slot_pool(int max_slots) {
    if (max_slots < 1) max_slots = 1;
    const int slot_cap = moe_opt_.enabled ? 8 : 32;
    if (max_slots > slot_cap) {
        throw std::runtime_error("Fail-closed: Qwen4 slot pool supports at most " + std::to_string(slot_cap) +
                                 " concurrent slots" + (moe_opt_.enabled ? " with --moe-cache-slots" : ""));
    }
    if (kv_asym() && max_slots > 1) {
        throw std::runtime_error("Fail-closed: KV layout " + q4_kv_layout_name(kv_layout_) +
                                 " has no multi-slot kernels (--max-concurrent 1 only)");
    }
    if ((int)slots_.size() >= max_slots) return;

    int L = total_state_layers();
    size_t k_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * k_row().data;
    size_t v_per_qsa_local  = (size_t)max_seq_ * qsa_hkv_local_ * v_row().data;
    size_t k_per_qsa_full   = (size_t)max_seq_ * cfg_.num_kv_heads * k_row().data;
    size_t v_per_qsa_full   = (size_t)max_seq_ * cfg_.num_kv_heads * v_row().data;
    size_t kv_scale_local   = (size_t)max_seq_ * qsa_hkv_local_ * kv_scale_row();
    size_t kv_scale_full    = (size_t)max_seq_ * cfg_.num_kv_heads * kv_scale_row();
    const size_t k_sink_local = kv_sink_bytes(kv_layout_.has_k_sink(), qsa_hkv_local_);
    const size_t v_sink_local = kv_sink_bytes(kv_layout_.has_v_sink(), qsa_hkv_local_);
    size_t kpool_bytes = (size_t)((max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim * 2;
    size_t gdn_c_qkv   = (size_t)(2 * gdn_hk_local_ * cfg_.gdn_k_head_dim + gdn_hv_local_ * cfg_.gdn_v_head_dim);

    int old_n = (int)slots_.size();
    slots_.resize(max_slots);

    // Slot 0 wraps the primary already-allocated buffers -> ZERO extra VRAM at C=1!
    if (old_n == 0) {
        auto& s0 = slots_[0];
        s0.S_state.resize(L, nullptr);
        s0.conv_ring.resize(L, nullptr);
        s0.raw_qkv_save.resize(L, nullptr);
        s0.ab_save.resize(L, nullptr);
        s0.k_cache.resize(L, nullptr);
        s0.v_cache.resize(L, nullptr);
        s0.k_scale.resize(L, nullptr);
        s0.v_scale.resize(L, nullptr);
        s0.k_sink.resize(L, nullptr);
        s0.v_sink.resize(L, nullptr);
        s0.idx_raw_k_ring.resize(L, nullptr);
        s0.idx_k_pool.resize(L, nullptr);
        if (kv_unified_) {
            s0.vm_k_cache.assign(L, -1);
            s0.vm_v_cache.assign(L, -1);
            s0.vm_k_scale.assign(L, -1);
            s0.vm_v_scale.assign(L, -1);
            s0.vm_idx_k_pool.assign(L, -1);
        }
        for (int l = 0; l < L; ++l) {
            const auto& lw = state_layer(l);
            if (lw.has_ple) s0.ple_conv_ring = lw.ple_conv_ring;
            if (lw.is_linear) {
                s0.S_state[l]      = lw.S_state;
                s0.conv_ring[l]    = lw.conv_ring;
                s0.raw_qkv_save[l] = lw.raw_qkv_save;
                s0.ab_save[l]      = lw.ab_save;
            } else {
                s0.k_cache[l]        = lw.k_cache;
                s0.v_cache[l]        = lw.v_cache;
                s0.k_scale[l]        = lw.k_scale;
                s0.v_scale[l]        = lw.v_scale;
                s0.k_sink[l]         = lw.k_sink;
                s0.v_sink[l]         = lw.v_sink;
                s0.idx_raw_k_ring[l] = lw.idx_raw_k_ring;
                s0.idx_k_pool[l]     = lw.idx_k_pool;
                if (kv_unified_ && l < (int)slot0_vm_k_.size()) {
                    s0.vm_k_cache[l]    = slot0_vm_k_[l];
                    s0.vm_v_cache[l]    = slot0_vm_v_[l];
                    s0.vm_k_scale[l]    = slot0_vm_ks_[l];
                    s0.vm_v_scale[l]    = slot0_vm_vs_[l];
                    s0.vm_idx_k_pool[l] = slot0_vm_pool_[l];
                }
            }
        }
        if (cfg_.has_mtp && tp_rank_ == 0) {
            s0.mtp_k_cache        = mtp_layer_.k_cache;
            s0.mtp_v_cache        = mtp_layer_.v_cache;
            s0.mtp_k_scale        = mtp_layer_.k_scale;
            s0.mtp_v_scale        = mtp_layer_.v_scale;
            s0.mtp_k_sink         = mtp_layer_.k_sink;
            s0.mtp_v_sink         = mtp_layer_.v_sink;
            s0.mtp_idx_raw_k_ring = mtp_layer_.idx_raw_k_ring;
            s0.mtp_idx_k_pool     = mtp_layer_.idx_k_pool;
            s0.mtp_h_save         = slot0_mtp_h_save_;
            if (kv_unified_) {
                s0.vm_mtp_k_cache    = slot0_vm_mtp_k_;
                s0.vm_mtp_v_cache    = slot0_vm_mtp_v_;
                s0.vm_mtp_k_scale    = slot0_vm_mtp_ks_;
                s0.vm_mtp_v_scale    = slot0_vm_mtp_vs_;
                s0.vm_mtp_idx_k_pool = slot0_vm_mtp_pool_;
            }
        }
        old_n = 1;
    }

    for (int s = old_n; s < max_slots; ++s) {
        auto& st = slots_[s];
        st.S_state.resize(L, nullptr);
        st.conv_ring.resize(L, nullptr);
        st.raw_qkv_save.resize(L, nullptr);
        st.ab_save.resize(L, nullptr);
        st.k_cache.resize(L, nullptr);
        st.v_cache.resize(L, nullptr);
        st.k_scale.resize(L, nullptr);
        st.v_scale.resize(L, nullptr);
        st.k_sink.resize(L, nullptr);
        st.v_sink.resize(L, nullptr);
        st.idx_raw_k_ring.resize(L, nullptr);
        st.idx_k_pool.resize(L, nullptr);
        if (kv_unified_) {
            st.vm_k_cache.assign(L, -1);
            st.vm_v_cache.assign(L, -1);
            st.vm_k_scale.assign(L, -1);
            st.vm_v_scale.assign(L, -1);
            st.vm_idx_k_pool.assign(L, -1);
        }
        for (int l = 0; l < L; ++l) {
            const auto& lw = state_layer(l);
            if (lw.has_ple) st.ple_conv_ring = l0_.alloc_device(32ULL * cfg_.hc_dim() * 2, 64);
            if (lw.is_linear) {
                const size_t save_rows = (size_t)std::min(max_decode_batch_, kMaxSingleVerifyM);
                st.S_state[l]      = l0_.alloc_device(gdn_sstate_layer_bytes(), 64);
                st.conv_ring[l]    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
                st.raw_qkv_save[l] = l0_.alloc_device(save_rows * gdn_c_qkv * 2, 64);
                st.ab_save[l]      = l0_.alloc_device(save_rows * (2 * gdn_hv_local_) * 2, 64);
            } else {
                st.idx_raw_k_ring[l] = l0_.alloc_device(64ULL * cfg_.indexer_head_dim * 2, 64);
                if (kv_unified_) {
                    st.vm_k_cache[l]    = l0_.vmem_reserve(k_per_qsa_local, &st.k_cache[l]);
                    st.vm_v_cache[l]    = l0_.vmem_reserve(v_per_qsa_local, &st.v_cache[l]);
                    if (kv_scaled()) {
                        st.vm_k_scale[l] = l0_.vmem_reserve(kv_scale_local, &st.k_scale[l]);
                        st.vm_v_scale[l] = l0_.vmem_reserve(kv_scale_local, &st.v_scale[l]);
                    }
                    if (k_sink_local) st.k_sink[l] = l0_.alloc_device(k_sink_local, 64);
                    if (v_sink_local) st.v_sink[l] = l0_.alloc_device(v_sink_local, 64);
                    st.vm_idx_k_pool[l] = l0_.vmem_reserve(kpool_bytes, &st.idx_k_pool[l]);
                } else {
                    const uint64_t kv_before = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
                    st.k_cache[l]        = l0_.alloc_device(k_per_qsa_local, 64);
                    st.v_cache[l]        = l0_.alloc_device(v_per_qsa_local, 64);
                    if (kv_scaled()) {
                        st.k_scale[l]    = l0_.alloc_device(kv_scale_local, 64);
                        st.v_scale[l]    = l0_.alloc_device(kv_scale_local, 64);
                    }
                    if (k_sink_local) st.k_sink[l] = l0_.alloc_device(k_sink_local, 64);
                    if (v_sink_local) st.v_sink[l] = l0_.alloc_device(v_sink_local, 64);
                    st.idx_k_pool[l]     = l0_.alloc_device(kpool_bytes, 64);
                    const uint64_t kv_after = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
                    vram_static_kv_bytes_ += (kv_after >= kv_before) ? (kv_after - kv_before) : 0ULL;
                }
            }
        }
        if (cfg_.has_mtp && tp_rank_ == 0) {
            st.mtp_idx_raw_k_ring = l0_.alloc_device(64ULL * cfg_.indexer_head_dim * 2, 64);
            st.mtp_h_save         = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.hc_dim() * 2, 64);
            if (kv_layout_.has_k_sink()) st.mtp_k_sink = l0_.alloc_device(kv_sink_bytes(true, cfg_.num_kv_heads), 64);
            if (kv_layout_.has_v_sink()) st.mtp_v_sink = l0_.alloc_device(kv_sink_bytes(true, cfg_.num_kv_heads), 64);
            if (kv_unified_) {
                st.vm_mtp_k_cache    = l0_.vmem_reserve(k_per_qsa_full, &st.mtp_k_cache);
                st.vm_mtp_v_cache    = l0_.vmem_reserve(v_per_qsa_full, &st.mtp_v_cache);
                if (kv_scaled()) {
                    st.vm_mtp_k_scale = l0_.vmem_reserve(kv_scale_full, &st.mtp_k_scale);
                    st.vm_mtp_v_scale = l0_.vmem_reserve(kv_scale_full, &st.mtp_v_scale);
                }
                st.vm_mtp_idx_k_pool = l0_.vmem_reserve(kpool_bytes, &st.mtp_idx_k_pool);
            } else {
                const uint64_t kv_before = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
                st.mtp_k_cache        = l0_.alloc_device(k_per_qsa_full, 64);
                st.mtp_v_cache        = l0_.alloc_device(v_per_qsa_full, 64);
                if (kv_scaled()) {
                    st.mtp_k_scale    = l0_.alloc_device(kv_scale_full, 64);
                    st.mtp_v_scale    = l0_.alloc_device(kv_scale_full, 64);
                }
                st.mtp_idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
                const uint64_t kv_after = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
                vram_static_kv_bytes_ += (kv_after >= kv_before) ? (kv_after - kv_before) : 0ULL;
            }
        }
    }
    if (kv_unified_ && l0_.vmem_ready()) {
        const size_t chunk = l0_.vmem_chunk_bytes();
        const size_t safety = (size_t)vram_reserve_kv_pool_bytes(l0_.total_vram_bytes_);
        const size_t fixed_used = (l0_.alloc_device_bytes_ >= l0_.vmem_physical_chunks() * chunk)
                                  ? (l0_.alloc_device_bytes_.load(std::memory_order_relaxed) - l0_.vmem_physical_chunks() * chunk) : l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
        size_t avail = (l0_.total_vram_bytes_ > fixed_used + safety) ? (l0_.total_vram_bytes_ - fixed_used - safety) : (256ULL << 20);
        size_t target_pool = (kv_pool_bytes_ > 0) ? std::min(kv_pool_bytes_, avail) : avail;
        // Never cap higher than what all slots x max_seq could ever map.
        size_t per_slot_max_chunks = 0;
        for (int l = 0; l < L; ++l) {
            if (slots_[0].vm_k_cache[l] >= 0) {
                per_slot_max_chunks += (k_per_qsa_local + chunk - 1) / chunk + (v_per_qsa_local + chunk - 1) / chunk;
                per_slot_max_chunks += (kpool_bytes + chunk - 1) / chunk;
                if (kv_scaled()) per_slot_max_chunks += 2 * ((kv_scale_local + chunk - 1) / chunk);
            }
        }
        if (slots_[0].vm_mtp_k_cache >= 0) {
            per_slot_max_chunks += (k_per_qsa_full + chunk - 1) / chunk + (v_per_qsa_full + chunk - 1) / chunk;
            per_slot_max_chunks += (kpool_bytes + chunk - 1) / chunk;
            if (kv_scaled()) per_slot_max_chunks += 2 * ((kv_scale_full + chunk - 1) / chunk);
        }
        const size_t all_slots_chunks = per_slot_max_chunks * (size_t)max_slots;
        size_t clamped_chunks = std::max(l0_.vmem_physical_chunks(), std::min(target_pool / chunk, all_slots_chunks));
        l0_.vmem_set_max_chunks(std::max<size_t>(clamped_chunks, 64));
        if (max_slots > 1) {
            std::fprintf(stderr,
                "[Qwen4] Unified paged KV pool ready: %d slots x max_seq=%d virtual (decode_batch=%d, rank=%d/%d) | "
                "physical pool=%.2f GiB (%zu x %zu MiB pages, %zu pooled ranges per slot, largest request %d tokens, kv=%s) | "
                "base VRAM=%.2f GiB\n",
                max_slots, max_seq_, max_decode_batch_, tp_rank_, tp_size_,
                (double)(l0_.vmem_max_chunks() * chunk) / (1024.0 * 1024.0 * 1024.0),
                l0_.vmem_max_chunks(), chunk >> 20, kv_slot_shapes_.size(), kv_pool_capacity_tokens(),
                q4_kv_layout_name(kv_layout_).c_str(),
                (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
        }
        return;
    }
    if (max_slots > 1 && l0_.total_vram_bytes_ > 0) {
        double used_gib = (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0);
        double tot_gib  = (double)l0_.total_vram_bytes_  / (1024.0 * 1024.0 * 1024.0);
        if (used_gib > tot_gib - 0.5) {
            std::fprintf(stderr,
                "[Qwen4] WARNING: %d slots x max_seq=%d uses %.2f GiB on %.2f GiB GPU (PCIe spillover likely!). "
                "Reduce --max-seq (e.g. 16384 or 8192) or --max-concurrent, or use --tp 2.\n",
                max_slots, max_seq_, used_gib, tot_gib);
        }
    }
    if (max_slots > 1) {
        std::fprintf(stderr, "[Qwen4] Slot pool ready: %d concurrent slots (max_seq=%d, decode_batch=%d, rank=%d/%d) | total VRAM=%.2f GiB\n",
                     max_slots, max_seq_, max_decode_batch_, tp_rank_, tp_size_,
                     (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
}

void Qwen4Engine::select_slot(int slot_id) {
    if (slots_.empty()) init_slot_pool(1);
    if (slot_id < 0 || slot_id >= (int)slots_.size())
        throw std::runtime_error("select_slot out of range");
    if (slot_id == active_slot_) return;
    invalidate_prefill_prefetch();
    // Save active slot's host token history
    slots_[active_slot_].token_history = std::move(token_history_);
    active_slot_ = slot_id;
    auto& st = slots_[slot_id];
    token_history_ = std::move(st.token_history);
    vision_ctx_ = Qwen4VisionContext{};
    vision_ctx_.mrope_delta = st.mrope_delta;
    vision_ctx_.rotary_tail = st.mrope_tail;
    for (int l = 0; l < total_state_layers(); ++l) {
        auto& lw = state_layer(l);
        if (lw.has_ple) lw.ple_conv_ring = st.ple_conv_ring;
        if (lw.is_linear) {
            lw.S_state      = st.S_state[l];
            lw.conv_ring    = st.conv_ring[l];
            lw.raw_qkv_save = st.raw_qkv_save[l];
            lw.ab_save      = st.ab_save[l];
        } else {
            lw.k_cache        = st.k_cache[l];
            lw.v_cache        = st.v_cache[l];
            lw.k_scale        = st.k_scale[l];
            lw.v_scale        = st.v_scale[l];
            lw.k_sink         = st.k_sink[l];
            lw.v_sink         = st.v_sink[l];
            lw.idx_raw_k_ring = st.idx_raw_k_ring[l];
            lw.idx_k_pool     = st.idx_k_pool[l];
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0 && st.mtp_k_cache != nullptr) {
        mtp_layer_.k_cache        = st.mtp_k_cache;
        mtp_layer_.v_cache        = st.mtp_v_cache;
        mtp_layer_.k_scale        = st.mtp_k_scale;
        mtp_layer_.v_scale        = st.mtp_v_scale;
        mtp_layer_.k_sink         = st.mtp_k_sink;
        mtp_layer_.v_sink         = st.mtp_v_sink;
        mtp_layer_.idx_raw_k_ring = st.mtp_idx_raw_k_ring;
        mtp_layer_.idx_k_pool     = st.mtp_idx_k_pool;
    }
}

void Qwen4Engine::reset_slot(int slot_id) {
    l0_.drain_deferred();
    select_slot(slot_id);
    if (kv_unified_) reclaim_slot_kv(slot_id);
    reset_state();
}

std::vector<int> Qwen4Engine::slot_kv_range_ids(const Q4SlotState& st) const {
    // Same order as kv_slot_ranges(): per QSA layer K, V, indexer pool, [K scale, V scale]; then MTP.
    std::vector<int> ids;
    ids.reserve(kv_slot_shapes_.size());
    const auto layer = [&](int k, int v, int pool, int ks, int vs) {
        ids.push_back(k);
        ids.push_back(v);
        ids.push_back(pool);
        if (kv_scaled()) {
            ids.push_back(ks);
            ids.push_back(vs);
        }
    };
    for (size_t l = 0; l < st.vm_k_cache.size(); ++l) {
        if (st.vm_k_cache[l] < 0) continue;
        layer(st.vm_k_cache[l], st.vm_v_cache[l], st.vm_idx_k_pool[l], st.vm_k_scale[l], st.vm_v_scale[l]);
    }
    if (st.vm_mtp_k_cache >= 0) {
        layer(st.vm_mtp_k_cache, st.vm_mtp_v_cache, st.vm_mtp_idx_k_pool, st.vm_mtp_k_scale, st.vm_mtp_v_scale);
    }
    if (ids.size() != kv_slot_shapes_.size() || std::find(ids.begin(), ids.end(), -1) != ids.end()) {
        throw std::runtime_error("Unified KV pool: slot ranges (" + std::to_string(ids.size()) +
                                 ") do not match the pool geometry (" + std::to_string(kv_slot_shapes_.size()) + ")");
    }
    return ids;
}

void Qwen4Engine::ensure_slot_kv_capacity(int slot_id, int needed_tokens) {
    if (!kv_unified_ || needed_tokens <= 0) return;
    if (slots_.empty()) init_slot_pool(1);
    if (slot_id < 0 || slot_id >= (int)slots_.size())
        throw std::runtime_error("ensure_slot_kv_capacity: slot_id out of range");
    const int req_tok = std::min(needed_tokens, max_seq_);
    auto& st = slots_[slot_id];
    if (req_tok <= st.mapped_kv_tokens) return; // O(1) hot path!

    // One transaction over every range of the slot: the pool maps all of them or none, so a failed grow
    // never leaves a half-mapped slot that mapped_kv_tokens does not describe. The byte targets come from
    // kv_slot_shapes_, the same table admission counts chunks with.
    const std::vector<int> ids = slot_kv_range_ids(st);
    std::vector<L0Runtime::VmemGrow> grows;
    grows.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) grows.push_back({ids[i], (size_t)kv_range_bytes(kv_slot_shapes_[i], (uint64_t)req_tok)});
    auto need_chunks = [&]() {
        const size_t chunk = l0_.vmem_chunk_bytes();
        uint64_t need = 0;
        for (const auto& g : grows) {
            const uint64_t want = kv_chunks_for_bytes(g.byte_end, chunk);
            const uint64_t have = l0_.vmem_range_mapped_chunks(g.range_id);
            if (want > have) need += want - have;
        }
        return need;
    };
    if (moe_lend_ && moe_lend_->lent() > 0) moe_kv_lend_reclaim(need_chunks());   // KV outranks the loan
    while (!l0_.vmem_ensure_mapped_all(grows)) {
        if (!kv_evict_idle_cb_ || !kv_evict_idle_cb_()) {
            throw Q4KvPoolExhausted(slot_id, req_tok, need_chunks(), l0_.vmem_available_chunks(), l0_.vmem_max_chunks(),
                                    kv_pool_capacity_tokens());
        }
    }

    // Compute exact covered token ceiling from the mapped chunk granularity (2 MiB -> 2,048 BF16 / 4,096 INT8 / 8,192 INT4 tokens at Hkv=2)
    // K and V rows differ in size under an asymmetric layout, so each side bounds the covered tokens on its own.
    const size_t chunk = l0_.vmem_chunk_bytes();
    size_t covered = (size_t)max_seq_;
    auto cover = [&](int rid, size_t tok_stride) {
        covered = std::min(covered, (l0_.vmem_range_mapped_chunks(rid) * chunk) / tok_stride);
    };
    for (size_t l = 0; l < st.vm_k_cache.size(); ++l) {
        if (st.vm_k_cache[l] >= 0) {
            cover(st.vm_k_cache[l], (size_t)qsa_hkv_local_ * k_row().data);
            cover(st.vm_v_cache[l], (size_t)qsa_hkv_local_ * v_row().data);
            break;
        }
    }
    if (st.vm_mtp_k_cache >= 0) {
        cover(st.vm_mtp_k_cache, (size_t)cfg_.num_kv_heads * k_row().data);
        cover(st.vm_mtp_v_cache, (size_t)cfg_.num_kv_heads * v_row().data);
    }
    st.mapped_kv_tokens = std::max(req_tok, (int)std::min<size_t>(covered, (size_t)max_seq_));
}

size_t Qwen4Engine::reclaim_slot_kv(int slot_id) {
    if (!kv_unified_ || slot_id < 0 || slot_id >= (int)slots_.size()) return 0;
    auto& st = slots_[slot_id];
    // Drain every in-flight immediate/recorded submission before unmapping any virtual page.
    l0_.sync();
    l0_.sync_queue();
    imm_dirty_ = false;
    size_t freed = 0;
    for (int id : slot_kv_range_ids(st)) freed += l0_.vmem_unmap_all(id);
    st.mapped_kv_tokens = 0;
    return freed;
}

int Qwen4Engine::kv_pool_capacity_tokens() const {
    if (!kv_unified_ || !l0_.vmem_ready() || kv_slot_shapes_.empty()) return max_seq_;
    return (int)kv_max_tokens_alone(kv_slot_shapes_, l0_.vmem_chunk_bytes(), l0_.vmem_max_chunks(), (uint64_t)max_seq_);
}

uint64_t Qwen4Engine::kv_slot_commit_chunks(int slot_id, int tokens, bool fresh) const {
    if (slot_id < 0 || slot_id >= (int)slots_.size())
        throw std::runtime_error("kv_slot_commit_chunks: slot_id out of range");
    std::vector<uint64_t> mapped;
    if (!fresh) {
        for (int id : slot_kv_range_ids(slots_[slot_id])) mapped.push_back(l0_.vmem_range_mapped_chunks(id));
    }
    const uint64_t t = (uint64_t)std::clamp(tokens, 0, max_seq_);
    return xe2::kv_slot_commit_chunks(kv_slot_shapes_, mapped, t, l0_.vmem_chunk_bytes());
}

KvAdmitVerdict Qwen4Engine::kv_pool_alone(int tokens) const {
    const uint64_t t = (uint64_t)std::clamp(tokens, 0, max_seq_);
    return kv_admit(0, xe2::kv_slot_commit_chunks(kv_slot_shapes_, {}, t, l0_.vmem_chunk_bytes()), l0_.vmem_max_chunks());
}

KvAdmitVerdict Qwen4Engine::kv_pool_admit(std::span<const KvSlotTarget> active, const KvSlotTarget& incoming) const {
    uint64_t committed = 0;
    for (const auto& a : active) committed += kv_slot_commit_chunks(a.slot_id, a.tokens, a.fresh);
    return kv_admit(committed, kv_slot_commit_chunks(incoming.slot_id, incoming.tokens, incoming.fresh),
                    l0_.vmem_max_chunks());
}

void Qwen4Engine::copy_slot_mtp_h(int slot_id, int n_rows) {
    if (!cfg_.has_mtp || tp_rank_ != 0 || n_rows <= 0 || n_rows > max_decode_batch_) return;
    if (slots_.empty()) init_slot_pool(1);
    if (slot_id < 0 || slot_id >= (int)slots_.size() || !slots_[slot_id].mtp_h_save) return;
    l0_.d2d(d_h_pre_mixer_, slots_[slot_id].mtp_h_save, (size_t)n_rows * cfg_.hc_dim() * 2);
    imm_dirty_ = true;
}

void Qwen4Engine::gather_multi_slot_host_inputs(const int* slot_ids, const int* tok_ids,
                                                const int* positions, int M, bool verify) {
    check_not_poisoned();
    const HostScope prof(HostPhase::Gather);
    active_stage_bank_ = 0;
    if (prefetch_ready_bank_ == 0) prefetch_ready_bank_ = -1; // bank 0 (h_emb_stage_/h_pos_stage_) is overwritten below
    const int H = cfg_.hidden_size;
    // History writes stay sequential: hash_at reads pos, pos-1 and pos-2, and a
    // later row of the same slot writes a higher position. Pointers are taken
    // after every resize so a push_back cannot dangle an earlier data().
    constexpr int kStackHists = 32;
    const int32_t* hist_stack[kStackHists] = {};
    std::vector<const int32_t*> hist_heap;
    const int32_t** hists = hist_stack;
    if (M > kStackHists) {
        hist_heap.resize((size_t)M);
        hists = hist_heap.data();
    }
    for (int m = 0; m < M; ++m) {
        int s   = slot_ids[m];
        int tid = tok_ids[m];
        int pos = positions[m];
        h_pos_stage_[m] = pos;
        std::memcpy(h_emb_stage_ + (size_t)m * H,
                    h_embed_tokens_.data() + (size_t)tid * H, (size_t)H * 2);
        // The active slot's durable history lives in token_history_ for the
        // legacy single-slot paths. Other slots keep theirs in SlotState.
        // Use that owner directly instead of copying the full history vector
        // into and back out of SlotState on every batched decode step.
        auto& hist = (s == active_slot_) ? token_history_ : slots_[s].token_history;
        if ((int)hist.size() < pos) hist.resize(pos, cfg_.eos_token_id);
        if ((int)hist.size() == pos) hist.push_back(tid);
        else hist[pos] = tid;
    }
    for (int m = 0; m < M; ++m) {
        const int s = slot_ids[m];
        auto& hist = (s == active_slot_) ? token_history_ : slots_[s].token_history;
        hists[m] = hist.data();
    }
    // One worker-pool dispatch for every slot row (decode and batched verify).
    if (M > 0) ngram_table_.gather_multi_positions(hists, positions, M, h_ple_stage_);
    // Speculative tokens can feed later PLE rows in this span, but are only
    // added to the durable history by commit_verify after acceptance.
    if (verify) {
        for (int m = 0; m < M; ++m) {
            if (m == 0 || slot_ids[m] != slot_ids[m - 1])
                (slot_ids[m] == active_slot_ ? token_history_ : slots_[slot_ids[m]].token_history)
                    .resize((size_t)positions[m]);
        }
    }
    bool any_mrope = false;
    for (int m = 0; m < M; ++m) {
        const auto& slot = slots_[slot_ids[m]];
        if (slot.mrope_delta != 0 || slot.mrope_tail.pos >= 0) { any_mrope = true; break; }
    }
    mrope_step_active_ = any_mrope;
    if (any_mrope) {
        for (int m = 0; m < M; ++m) {
            const auto& slot = slots_[slot_ids[m]];
            const auto rp = slot.mrope_tail.position(positions[m], slot.mrope_delta);
            std::copy(rp.begin(), rp.end(), h_mrope_stage_ + m * 3);
        }
    }
}

// Row table of one slot-registry column and state layer: entry m is the slot of decode row m
// (qwen4_ms_build_tables writes it at the top of every batched step).
void* Qwen4Engine::ms_col(int col, int state_l) const {
    return static_cast<uint64_t*>(d_ms_tbl_) +
           ((size_t)col * (size_t)total_state_layers() + (size_t)state_l) * (size_t)kMsRows;
}

bool Qwen4Engine::ms_registry_ready() const {
    const int L = total_state_layers();
    const int S = (int)slots_.size();
    return L > 0 && S > 0 && S <= kMsRows &&
           d_ms_reg_ != nullptr && d_ms_tbl_ != nullptr &&
           ms_reg_layers_ == L &&
           ms_reg_shadow_.size() == (size_t)8 * (size_t)L * (size_t)kMsRows;
}

// Slot registry behind the batched multi-slot kernels: true when d_ms_reg_ holds the device pointers of
// every slot. Must be called outside command-list recording (submit_multi_slot_async) so any upload runs
// on the immediate list and is drained before recorded graphs execute.
bool Qwen4Engine::ms_registry_current() {
    const int L = total_state_layers();
    const int S = (int)slots_.size();
    if (L <= 0 || S <= 0 || S > kMsRows) return false;
    const auto ptr_of = [&](int col, int lay, int s) -> uint64_t {
        const Q4SlotState& st = slots_[s];
        switch (col) {
            case 0:  return (uint64_t)(uintptr_t)st.k_cache[lay];
            case 1:  return (uint64_t)(uintptr_t)st.v_cache[lay];
            case 2:  return (uint64_t)(uintptr_t)st.k_scale[lay];
            case 3:  return (uint64_t)(uintptr_t)st.v_scale[lay];
            case 4:  return (uint64_t)(uintptr_t)st.idx_raw_k_ring[lay];
            case 5:  return (uint64_t)(uintptr_t)st.idx_k_pool[lay];
            case 6:  return (uint64_t)(uintptr_t)st.conv_ring[lay];
            default: return (uint64_t)(uintptr_t)st.S_state[lay];
        }
    };
    const size_t ent = (size_t)8 * (size_t)L * (size_t)kMsRows;
    if (d_ms_reg_ != nullptr && ms_reg_layers_ == L && ms_reg_shadow_.size() == ent) {
        bool same = true;
        for (int col = 0; same && col < 8; ++col)
            for (int lay = 0; same && lay < L; ++lay) {
                const uint64_t* sh = ms_reg_shadow_.data() + ((size_t)col * L + lay) * kMsRows;
                for (int s = 0; s < S; ++s)
                    if (sh[s] != ptr_of(col, lay, s)) { same = false; break; }
            }
        if (same) return true;
    }
    if (d_ms_reg_ == nullptr || ms_reg_layers_ != L) {
        void* reg = nullptr;
        void* tbl = nullptr;
        uint64_t* host = nullptr;
        try {
            if (d_ms_reg_ != nullptr) {
                const size_t old = (size_t)8 * (size_t)ms_reg_layers_ * (size_t)kMsRows * sizeof(uint64_t);
                l0_.free_device(d_ms_tbl_, old);
                l0_.free_device(d_ms_reg_, old);
                l0_.free_host(h_ms_reg_);
                d_ms_tbl_ = nullptr;
                d_ms_reg_ = nullptr;
                h_ms_reg_ = nullptr;
                ms_reg_shadow_.clear();
                ms_reg_layers_ = 0;
            }
            reg  = l0_.alloc_device(ent * sizeof(uint64_t), 64);
            tbl  = l0_.alloc_device(ent * sizeof(uint64_t), 64);
            host = static_cast<uint64_t*>(l0_.alloc_host(ent * sizeof(uint64_t), 64));
            d_ms_reg_  = reg;
            d_ms_tbl_  = tbl;
            h_ms_reg_  = host;
            ms_reg_layers_ = L;
        } catch (...) {
            try {
                if (host) l0_.free_host(host);
                if (tbl)  l0_.free_device(tbl, ent * sizeof(uint64_t));
                if (reg)  l0_.free_device(reg, ent * sizeof(uint64_t));
            } catch (...) {}
            return false; // VRAM budget: the per-span loop needs no registry
        }
    }
    // Nothing in flight may still read the registry or its staging when either is rewritten.
    l0_.sync();
    l0_.sync_queue();
    std::fill(h_ms_reg_, h_ms_reg_ + ent, 0);
    size_t i = 0;
    for (int col = 0; col < 8; ++col)
        for (int lay = 0; lay < L; ++lay)
            for (int s = 0; s < kMsRows; ++s, ++i)
                h_ms_reg_[i] = (s < S) ? ptr_of(col, lay, s) : 0;
    ms_reg_shadow_.assign(h_ms_reg_, h_ms_reg_ + ent);
    l0_.h2d(d_ms_reg_, h_ms_reg_, ent * sizeof(uint64_t));
    imm_dirty_ = true;
    return true;
}

void Qwen4Engine::enqueue_multi_slot_step_body(const int* slot_ids, const int* positions, int M,
                                              bool compute_topk, bool verify) {
    if (kv_asym()) {
        throw std::runtime_error("Fail-closed: KV layout " + q4_kv_layout_name(kv_layout_) + " has no multi-slot kernels");
    }
    if (verify && M > kMsRows) {
        throw std::runtime_error("Fail-closed: multi-slot verify M=" + std::to_string(M) +
                                 " exceeds the bit-exact multi-slot verify limit " + std::to_string(kMsRows));
    }
    step_decode_rows_ = q4_step_decode_rows(/*decode_step=*/true, max_decode_batch_);
    const int H = cfg_.hidden_size;
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)M * sizeof(int));
    if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    if (owns_layer(cfg_.ple_layer_idx)) l0_.h2d(d_ple_in_, h_ple_stage_, (size_t)M * cfg_.ple_embed_dim * 2);
    if (pp_front()) {
        l0_.h2d(d_emb_in_,    h_emb_stage_, (size_t)M * H * 2);
        l0_.launch(k_embed_rep4_, (uint32_t)(((H + 7) / 8 + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_emb_in_, d_hc_state_, H);
    }

    const int commit = verify ? 0 : 1;
    const int save = verify ? 1 : 0;
    // Every row must equal serial greedy (M = 1), verify or not: rows past 8 run the kernels that reduce in M = 1
    // order (9..16 rows in one pass, 17..32 rows in <= 16-row exact slices). Rows are independent, so slots sharing
    // the batch do not change a row's result.
    const bool exact_m1 = verify ? (M > 8 && M <= kMsRows) : q4_plain_exact_m1(M);
    const auto span_size = [&](int row) {
        int n = 1;
        while (row + n < M && slot_ids[row + n] == slot_ids[row]) ++n;
        return n;
    };
    if (verify) {
        for (int m = 0; m < M;) {
            const int n = span_size(m);
            if (n > kMaxSingleVerifyM) {
                throw std::runtime_error("Fail-closed: multi-slot verify slot span " + std::to_string(n) +
                                         " exceeds per-slot verify limit " + std::to_string(kMaxSingleVerifyM));
            }
            m += n;
        }
    }

    // Batched pointer-table path (kernels/qwen4_multislot.cl): serial multi-slot decode, one row per slot, on
    // a single non-pipelined GPU. Verify rows, mrope, INT4 KV, multi-row spans and TP / --pp stages keep the
    // per-span loops below. One launch per step turns the slot registry into this step's row tables.
    static const bool ms_batch_disabled = env_flag_on("XE_NO_MS_BATCH");
    bool ms_rows = !ms_batch_disabled && mod_q4_ms_ != nullptr && !verify && !mrope_step_active_ &&
                   (kv_sym(Q4KvQuant::Bf16) || kv_sym(Q4KvQuant::Int8)) && M >= 2 && M <= std::min(kMsRows, max_decode_batch_) &&
                   tp_size_ == 1 && !pp_stage() && ms_registry_ready();
    for (int m = 0; ms_rows && m < M; ++m)
        if (span_size(m) != 1 || slot_ids[m] < 0 || slot_ids[m] >= (int)slots_.size()) ms_rows = false;
    if (ms_rows) {
        uint64_t sid[4] = {0u, 0u, 0u, 0u};
        for (int m = 0; m < M; ++m) sid[m >> 3] |= (uint64_t)(slot_ids[m] & 0xFF) << ((m & 7) * 8);
        const int L = total_state_layers();
        l0_.launch(k_ms_build_, (uint32_t)((8 * L * kMsRows + 255) / 256), 1u, 1u, 256, 1, 1,
                   d_ms_reg_, d_ms_tbl_, M, L, kMsRows, sid[0], sid[1], sid[2], sid[3]);
    }

    static const bool no_fused_ar_ms      = env_flag_on("XE_NO_TP_FUSED_AR");
    static const bool force_host_fused_ms = (std::getenv("XE_TP_HOST_FUSED_AR") != nullptr &&
                                             std::atoi(std::getenv("XE_TP_HOST_FUSED_AR")) != 0);
    const bool i8_hc_ok_ms = (!layers_.empty() && q4_is_vnni_row_i8(layers_[layer_begin_].attn_hc.down_proj) &&
                              q4_is_vnni_row_i8(layers_[layer_begin_].attn_hc.up_proj) &&
                              cfg_.hidden_size == 2048 && cfg_.hc_lowrank == 256);
    const bool fuse_ar_ms = !no_fused_ar_ms && i8_hc_ok_ms && tp_size_ > 1 &&
                            (tp_peer_p2p_ ? (M == 1) : (force_host_fused_ms && M <= 8));
    bool pending_ar_ms = false;

    auto run_ms_layer = [&](const Q4LayerWeights& lw, int l, int state_l, bool has_prev, bool next_will_flush) {
        if (l == cfg_.ple_layer_idx) {
            if (has_prev) {
                if (pending_ar_ms) { enqueue_tp_allreduce(d_blk_out_, M); pending_ar_ms = false; }
                l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                           d_hc_state_, d_blk_out_, d_hc_inj_, H);
                has_prev = false;
            }

            launch_ple_linear(d_ple_in_, lw.ple_key_proj, d_ple_key_, M, cfg_.hc_dim(), cfg_.ple_embed_dim, exact_m1);
            launch_ple_linear(d_ple_in_, lw.ple_val_proj, d_ple_val_, M, H, cfg_.ple_embed_dim, exact_m1);
            l0_.launch(k_ple_gate_norm_, (uint32_t)(H == 2048 && M >= 128 ? 1 : 4), (uint32_t)M, 1, 256, 1, 1,
                       d_ple_key_, d_ple_val_, d_hc_state_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                       d_ple_gv_, d_ple_gvn_, H, cfg_.rms_norm_eps);
            for (int m = 0; m < M;) {
                const int n = span_size(m);
                void* gv_m  = static_cast<uint16_t*>(d_ple_gv_)   + (size_t)m * cfg_.hc_dim();
                void* gvn_m = static_cast<uint16_t*>(d_ple_gvn_)  + (size_t)m * cfg_.hc_dim();
                void* hc_m  = static_cast<uint16_t*>(d_hc_state_) + (size_t)m * cfg_.hc_dim();
                void* pos_m = static_cast<int*>(d_positions_)     + m;
                launch_ple_conv(gv_m, gvn_m, lw.ple_conv1d_w, slots_[slot_ids[m]].ple_conv_ring, hc_m,
                                pos_m, n, cfg_.hc_dim(), commit, 0);
                m += n;
            }
        }

        // Batched Attention HC across ALL M concurrent slots!
        void* rs_a = attn_hc_rot_signs(lw, M, exact_m1);
        void* xr_a = launch_hc(lw.attn_hc, d_hc_state_, d_blk_out_, d_hc_inj_, has_prev, d_mixed_, d_hc_inj_, M,
                               pending_ar_ms && has_prev, rs_a ? d_dense_x_rot_ : nullptr, rs_a, exact_m1);
        pending_ar_ms = false;
        if (!dflash_tap_slot_.empty() && dflash_tap_slot_[l] >= 0) {
            l0_.d2d(static_cast<uint16_t*>(dflash_taps_) + (size_t)dflash_tap_slot_[l] * max_batch_ * H,
                    d_mixed_, (size_t)M * H * 2);
        }

        if (lw.is_linear) {
            int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv;
            int c_qkv = 2 * Hk * cfg_.gdn_k_head_dim + Hv * cfg_.gdn_v_head_dim, in_stride = c_qkv + Hv * cfg_.gdn_v_head_dim, z_off = c_qkv;
            // Batched in_proj across ALL M slots!
            launch_linear(lw.in_proj_qkvz, d_mixed_, d_qkvz_, M, xr_a, exact_m1);
            launch_lora_gdn_in(lw, d_mixed_, M);
            launch_bf16_linear(d_mixed_, lw.in_proj_ab_w, d_ab_, M, ab_stride, H, exact_m1);
            if (ms_rows) {
                // One fused conv1d + GDN recurrence launch for all M slots, each on its own ring and S state.
                l0_.launch(k_ms_gdn_core_, (uint32_t)Hv, 1u, (uint32_t)M, 512, 1, 1,
                           d_qkvz_, d_ab_, lw.A_log, lw.dt_bias, lw.conv1d_w, ms_col(6, state_l), ms_col(7, state_l),
                           d_positions_, d_gdn_o_, Hk, Hv, in_stride, ab_stride, commit);
            } else {
                for (int m = 0; m < M;) {
                    const int n = span_size(m);
                    auto& sl = slots_[slot_ids[m]];
                    void* qkvz_m = static_cast<uint16_t*>(d_qkvz_)     + (size_t)m * in_stride;
                    void* qkvc_m = static_cast<uint16_t*>(d_qkv_conv_) + (size_t)m * c_qkv;
                    void* ab_m   = static_cast<uint16_t*>(d_ab_)       + (size_t)m * ab_stride;
                    void* go_m   = static_cast<uint16_t*>(d_gdn_o_)    + (size_t)m * (Hv * cfg_.gdn_v_head_dim);
                    void* pos_m  = static_cast<int*>(d_positions_)     + m;
                    void* raw = verify ? sl.raw_qkv_save[state_l] : d_dummy_;
                    if (use_gdn_fast_m8_ && n > 1) {
                        l0_.launch(k_gdn_conv_m8_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)n, 1, 256, 1, 1,
                                   qkvz_m, lw.conv1d_w, sl.conv_ring[state_l], qkvc_m, raw,
                                   ab_m, verify ? sl.ab_save[state_l] : d_dummy_, pos_m,
                                   n, c_qkv, in_stride, ab_stride, commit, save);
                        l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                                   qkvc_m, ab_m, lw.A_log, lw.dt_bias, sl.S_state[state_l], go_m,
                                   n, Hk, Hv, ab_stride, commit, 1);
                    } else {
                        l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                                   qkvz_m, lw.conv1d_w, sl.conv_ring[state_l], qkvc_m, raw, d_dummy_,
                                   pos_m, n, c_qkv, in_stride, 0, 0, commit, save);
                        if (verify) l0_.d2d(sl.ab_save[state_l], ab_m, (size_t)n * ab_stride * 2);
                        l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                                   qkvc_m, ab_m, lw.A_log, lw.dt_bias, sl.S_state[state_l], go_m,
                                   n, Hk, Hv, ab_stride, commit, 1);
                    }
                    m += n;
                }
            }
            // Batched norm_sigmoid_gate + out_proj + TP AllReduce across ALL M slots!
            launch_gdn_output(lw, M, z_off, in_stride, Hv, true, nullptr, exact_m1);
            if (fuse_ar_ms) pending_ar_ms = true; else enqueue_tp_allreduce(d_blk_out_, M);
        } else {
            const int Hq = lw.attn_o_proj.K / cfg_.head_dim;
            const int Hkv = (lw.qkv_gate_proj.N - Hq * 2 * cfg_.head_dim) / (2 * cfg_.head_dim);
            const int D = cfg_.head_dim;
            const int gqa = Hq / Hkv;
            const float scale = 1.0f / std::sqrt((float)D);
            const int qkvg_stride = lw.qkv_gate_proj.N;

            // Batched QKV+Gate & Indexer QK projection across ALL M slots!
            launch_linear(lw.qkv_gate_proj, d_mixed_, d_qkv_gate_, M, xr_a, exact_m1);
            launch_lora_qkv(lw, d_mixed_, M);
            launch_bf16_linear(d_mixed_, lw.idx_qk_w, d_idx_qk_, M, cfg_.idx_qk_dim(), H, exact_m1);

            // All slots dense or all sparse share one launch per kernel; mixed dense+sparse buckets keep the per-span loop.
            // The sparse score writes one row per slot into d_idx_scores_, which holds min(max_batch_, 128) rows.
            int ms_max_b = 0, ms_min_b = 5;
            for (int m = 0; m < M; ++m) {
                const int b = depth_bucket(positions[m]);
                ms_max_b = std::max(ms_max_b, b);
                ms_min_b = std::min(ms_min_b, b);
            }
            const Q4MsAttnPlan ms_plan = q4_plan_ms_attn(
                ms_rows, kv_sym(Q4KvQuant::Int8), attn_xmx_, k_ms_attn_s1_xmx_ != nullptr,
                ms_min_b, ms_max_b, M, std::min(max_batch_, 128), gqa, D);
            if (ms_plan.mode != Q4MsAttnMode::FallbackPerSpan) {
                void* k_ptrs    = ms_col(0, state_l);
                void* v_ptrs    = ms_col(1, state_l);
                void* ks_ptrs   = ms_col(2, state_l);
                void* vs_ptrs   = ms_col(3, state_l);
                void* ring_ptrs = ms_col(4, state_l);
                void* pool_ptrs = ms_col(5, state_l);
                if (kv_sym(Q4KvQuant::Int8)) {
                    l0_.launch(k_ms_qkv_rope_i8_, (uint32_t)(Hq + Hkv), 1u, (uint32_t)M, 128, 1, 1,
                               d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                               k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_q_, d_gate_, Hq, Hkv, cfg_.rms_norm_eps);
                } else {
                    l0_.launch(k_ms_qkv_rope_, (uint32_t)(Hq + Hkv), 1u, (uint32_t)M, 16, 1, 1,
                               d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                               k_ptrs, v_ptrs, d_q_, d_gate_, Hq, Hkv, cfg_.rms_norm_eps);
                }
                // Match single-slot order: pool completed 4-token group before updating the raw K ring.
                l0_.launch(k_ms_idx_pool_, 1u, 1u, (uint32_t)M, 64, 1, 1,
                           d_idx_qk_, ring_ptrs, d_inv_freq_, lw.idx_k_ln, pool_ptrs, d_positions_, cfg_.rms_norm_eps);
                l0_.launch(k_ms_idx_qk_prep_, 5u, 1u, (uint32_t)M, 64, 1, 1,
                           d_idx_qk_, d_positions_, d_inv_freq_, lw.idx_q_ln, ring_ptrs, d_idx_q_, cfg_.rms_norm_eps);
                if (ms_plan.mode != Q4MsAttnMode::Sparse) {
                    const int num_splits = ms_plan.num_splits;
                    if (ms_plan.mode == Q4MsAttnMode::DenseInt8) {
                        l0_.launch(k_ms_attn_s1_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                                   (uint32_t)(gqa * 16), 1, 1,
                                   d_q_, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_positions_,
                                   d_mid_o_, d_mid_ml_, d_attn_out_, Hq, Hkv, D, num_splits, scale);
                    } else if (ms_plan.mode == Q4MsAttnMode::DenseBf16Xmx) {
                        l0_.launch(k_ms_attn_s1_xmx_, (uint32_t)num_splits, q4_xmx_attn_grid_y(Hkv, gqa), (uint32_t)M,
                                   256, 1, 1,
                                   d_q_, k_ptrs, v_ptrs, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                                   Hq, Hkv, D, num_splits, scale);
                    } else {
                        l0_.launch(k_ms_attn_s1_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                                   (uint32_t)(gqa * 16), 1, 1,
                                   d_q_, k_ptrs, v_ptrs, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                                   Hq, Hkv, D, num_splits, scale);
                    }
                    if (num_splits > 1) {
                        l0_.launch(k_ms_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                                   d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
                    }
                } else {
                    int score_stride = 0;
                    for (int m = 0; m < M; ++m)
                        score_stride = std::max(score_stride, bucket_score_stride(depth_bucket(positions[m])));
                    const int sp_splits = ms_plan.num_splits;
                    l0_.launch(k_ms_idx_score_, (uint32_t)((score_stride + 15) / 16), 1u, (uint32_t)M, 256, 1, 1,
                               d_idx_q_, pool_ptrs, d_positions_, d_idx_scores_, score_stride);
                    launch_qsa_topk512(d_idx_scores_, d_positions_, d_idx_sel_, M, score_stride);
                    for (int hb = 0; hb < gqa; hb += 8) {
                        if (kv_sym(Q4KvQuant::Int8)) {
                            l0_.launch(k_ms_sparse_s1_i8_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                                       d_q_, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, d_idx_sel_, d_positions_,
                                       d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                        } else {
                            l0_.launch(k_ms_sparse_s1_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                                       d_q_, k_ptrs, v_ptrs, d_idx_sel_, d_positions_,
                                       d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                        }
                    }
                    l0_.launch(k_ms_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, sp_splits);
                }
            } else {
                // Each slot has a contiguous causal span within the shared projection batch.
                for (int m = 0; m < M;) {
                    const int n = span_size(m);
                    auto& sl = slots_[slot_ids[m]];
                    int b_m = depth_bucket(positions[m + n - 1]);
                    int num_splits = bucket_splits(b_m);
                    bool use_sparse = (b_m >= 2);
                    void* qkvg_m = static_cast<uint16_t*>(d_qkv_gate_) + (size_t)m * qkvg_stride;
                    void* q_m    = static_cast<uint16_t*>(d_q_)        + (size_t)m * (Hq * D);
                    void* g_m    = static_cast<uint16_t*>(d_gate_)     + (size_t)m * (Hq * D);
                    void* ao_m   = static_cast<uint16_t*>(d_attn_out_) + (size_t)m * (Hq * D);
                    void* iqk_m  = static_cast<uint16_t*>(d_idx_qk_)   + (size_t)m * cfg_.idx_qk_dim();
                    void* iq_m   = static_cast<uint16_t*>(d_idx_q_)    + (size_t)m * cfg_.idx_q_dim();
                    void* pos_m  = static_cast<int*>(d_positions_)     + m;

                    const uint32_t pool_groups = (uint32_t)((n + 3) / 4);
                    if (mrope_step_active_) {
                        void* mr_m = static_cast<int*>(d_mrope_pos_) + (size_t)m * 3u;
                        if (kv_is_manifold()) {
                            l0_.launch(k_qkv_gate_mrope_mf_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 16, 1, 1,
                                       qkvg_m, pos_m, mr_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], sl.k_sink[state_l], sl.v_sink[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else if (kv_sym(Q4KvQuant::Int4)) {
                            l0_.launch(k_qkv_gate_mrope_i4_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 128, 1, 1,
                                       qkvg_m, pos_m, mr_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else if (kv_sym(Q4KvQuant::Int8)) {
                            l0_.launch(k_qkv_gate_mrope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 128, 1, 1,
                                       qkvg_m, pos_m, mr_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else {
                            l0_.launch(k_qkv_gate_mrope_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 128, 1, 1,
                                       qkvg_m, pos_m, mr_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        }
                        const auto [t, h, w] = sl.mrope_tail.position(positions[m] & ~3, sl.mrope_delta);
                        l0_.launch(k_idx_pool_mrope_, pool_groups, 1u, 1, 64, 1, 1,
                                   iqk_m, sl.idx_raw_k_ring[state_l], d_inv_freq_, lw.idx_k_ln, sl.idx_k_pool[state_l],
                                   pos_m, n, cfg_.rms_norm_eps, mr_m, t, h, w);
                        l0_.launch(k_idx_qk_mrope_, (uint32_t)(cfg_.indexer_n_heads + cfg_.indexer_kv_heads), (uint32_t)n, 1, 64, 1, 1,
                                   iqk_m, pos_m, d_inv_freq_, lw.idx_q_ln, iq_m, sl.idx_raw_k_ring[state_l],
                                   n, cfg_.rms_norm_eps, mr_m);
                    } else {
                        if (kv_is_manifold()) {
                            l0_.launch(k_qkv_gate_rope_mf_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 16, 1, 1,
                                       qkvg_m, pos_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], sl.k_sink[state_l], sl.v_sink[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else if (kv_sym(Q4KvQuant::Int4)) {
                            l0_.launch(k_qkv_gate_rope_i4_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 128, 1, 1,
                                       qkvg_m, pos_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else if (kv_sym(Q4KvQuant::Int8)) {
                            l0_.launch(k_qkv_gate_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)n, 1, 128, 1, 1,
                                       qkvg_m, pos_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        } else {
                            l0_.launch(k_qkv_gate_rope_, (uint32_t)(n >= 16 ? (Hq + Hkv + 7) / 8 : Hq + Hkv), (uint32_t)n, 1, n >= 16 ? 128 : 16, 1, 1,
                                       qkvg_m, pos_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                                       q_m, g_m, sl.k_cache[state_l], sl.v_cache[state_l], Hq, Hkv, cfg_.rms_norm_eps);
                        }
                        if (n <= 60 && k_idx_qk_pool_ != nullptr) {
                            l0_.launch(k_idx_qk_pool_, (uint32_t)(cfg_.indexer_n_heads + cfg_.indexer_kv_heads), (uint32_t)n, 1, 64, 1, 1,
                                       iqk_m, d_inv_freq_, lw.idx_q_ln, lw.idx_k_ln,
                                       iq_m, sl.idx_raw_k_ring[state_l], sl.idx_k_pool[state_l], pos_m, n, cfg_.rms_norm_eps);
                        } else {
                            l0_.launch(k_idx_pool_, pool_groups, 1u, 1, 64, 1, 1,
                                       iqk_m, sl.idx_raw_k_ring[state_l], d_inv_freq_, lw.idx_k_ln, sl.idx_k_pool[state_l],
                                       pos_m, n, cfg_.rms_norm_eps);
                            l0_.launch(k_idx_qk_prep_, (uint32_t)(cfg_.indexer_n_heads + cfg_.indexer_kv_heads), (uint32_t)n, 1, 64, 1, 1,
                                       iqk_m, pos_m, d_inv_freq_, lw.idx_q_ln, iq_m, sl.idx_raw_k_ring[state_l],
                                       n, cfg_.rms_norm_eps);
                        }
                    }

                    if (!use_sparse) {
                        if (kv_is_manifold()) {
                            l0_.launch(k_attn_dec_s1_mf_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)n,
                                       (uint32_t)(gqa * 16), 1, 1,
                                       q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], sl.k_sink[state_l], sl.v_sink[state_l], pos_m,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                        } else if (kv_sym(Q4KvQuant::Int4)) {
                            l0_.launch(k_attn_dec_s1_i4_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)n,
                                       (uint32_t)(gqa * 16), 1, 1,
                                       q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], pos_m,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                        } else if (kv_sym(Q4KvQuant::Int8)) {
                            l0_.launch(k_attn_dec_s1_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)n,
                                       (uint32_t)(gqa * 16), 1, 1,
                                       q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], pos_m,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                        } else if (attn_xmx_ && num_splits > 1 && q4_xmx_attn_gqa_supported(gqa, D)) {
                            l0_.launch(k_attn_dec_s1_xmx_, (uint32_t)num_splits, q4_xmx_attn_grid_y(Hkv, gqa), (uint32_t)n,
                                       256, 1, 1,
                                       q_m, sl.k_cache[state_l], sl.v_cache[state_l], pos_m,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                        } else {
                            l0_.launch(k_attn_dec_s1_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)n,
                                       (uint32_t)(gqa * 16), 1, 1,
                                       q_m, sl.k_cache[state_l], sl.v_cache[state_l], pos_m,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                        }
                        if (num_splits > 1) {
                            l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)n, 1, 256, 1, 1,
                                       d_mid_o_, d_mid_ml_, ao_m, Hq, D, num_splits);
                        }
                    } else {
                        int score_stride = bucket_score_stride(b_m);
                        if (verify && score_stride >= 1024) {
                            l0_.launch(k_idx_score_xmx_, (uint32_t)((score_stride + 63) / 64), (uint32_t)((n + 15) / 16), 1, 128, 1, 1,
                                       iq_m, sl.idx_k_pool[state_l], pos_m, d_idx_scores_, n, score_stride);
                        } else {
                            l0_.launch(k_idx_score_, (uint32_t)((score_stride + 15) / 16), (uint32_t)n, 1, 256, 1, 1,
                                       iq_m, sl.idx_k_pool[state_l], pos_m, d_idx_scores_, score_stride);
                        }
                        launch_qsa_topk512(d_idx_scores_, pos_m, d_idx_sel_, n, score_stride);
                        int sp_splits = std::min(num_splits, 64);
                        for (int hb = 0; hb < gqa; hb += 8) {
                            if (kv_is_manifold()) {
                                l0_.launch(k_qsa_sparse_s1_mf_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)n, 128, 1, 1,
                                           q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], sl.k_sink[state_l], sl.v_sink[state_l], d_idx_sel_, pos_m,
                                           d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                            } else if (kv_sym(Q4KvQuant::Int4)) {
                                l0_.launch(k_qsa_sparse_s1_i4_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)n, 128, 1, 1,
                                           q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], d_idx_sel_, pos_m,
                                           d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                            } else if (kv_sym(Q4KvQuant::Int8)) {
                                l0_.launch(k_qsa_sparse_s1_i8_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)n, 128, 1, 1,
                                           q_m, sl.k_cache[state_l], sl.v_cache[state_l], sl.k_scale[state_l], sl.v_scale[state_l], d_idx_sel_, pos_m,
                                           d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                            } else {
                                l0_.launch(k_qsa_sparse_s1_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)n, 128, 1, 1,
                                           q_m, sl.k_cache[state_l], sl.v_cache[state_l], d_idx_sel_, pos_m,
                                           d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale, hb);
                            }
                        }
                        l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)n, 1, 256, 1, 1,
                                   d_mid_o_, d_mid_ml_, ao_m, Hq, D, sp_splits);
                    }
                    m += n;
                }
            }
            // Batched output gate + o_proj + TP AllReduce across ALL M slots!
            launch_qsa_output(lw, d_blk_out_, M, Hq * D, true, exact_m1);
            if (fuse_ar_ms) pending_ar_ms = true; else enqueue_tp_allreduce(d_blk_out_, M);
        }

        // Batched MLP HC + Batched MoE + TP AllReduce across ALL M slots!
        void* rs_m = mlp_hc_rot_signs(lw, M, exact_m1);
        void* xr_m = launch_hc(lw.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M,
                               pending_ar_ms, rs_m ? d_moe_x_rot_ : nullptr, rs_m, exact_m1);
        pending_ar_ms = false;
        launch_moe(lw, d_mixed_, d_blk_out_, M, xr_m != nullptr, exact_m1);
        if (fuse_ar_ms && !next_will_flush) pending_ar_ms = true; else enqueue_tp_allreduce(d_blk_out_, M);
    };


    auto flush_ms_hc = [&]() {
        if (pending_ar_ms) { enqueue_tp_allreduce(d_blk_out_, M); pending_ar_ms = false; }
        l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_hc_state_, d_blk_out_, d_hc_inj_, H);
    };

    if (!loop_.enabled) {
        for (int l = layer_begin_; l < layer_end_; ++l) {
            bool next_flush = (l + 1 == layer_end_) || (l + 1 == cfg_.ple_layer_idx);
            run_ms_layer(layers_[l], l, l - layer_begin_, l > layer_begin_, next_flush);
        }
    } else {
        const size_t hc_bytes = (size_t)M * 8192ULL * 2ULL;

        for (int l = 0; l < 12; ++l) {
            bool next_flush = (l + 1 == cfg_.ple_layer_idx) || (l == 11);
            run_ms_layer(layers_[l], l, l, l > 0, next_flush);
        }
        flush_ms_hc();
        l0_.d2d(d_loop_anchor_, d_hc_state_, hc_bytes);

        for (int l = 12; l < 28; ++l) {
            run_ms_layer(layers_[l], l, l, l > 12, l == 27);
        }
        flush_ms_hc();
        l0_.d2d(d_loop_sp_, d_hc_state_, hc_bytes);

        for (int p = 1; p < loop_.num_passes; ++p) {
            const int pi = p - 1;
            launch_loop_entry(pi, d_loop_anchor_, d_loop_sp_, d_hc_state_, M);
            bool has_prev_l = false;
            for (int k = 0; k < 16; ++k) {
                const int l = 12 + k;
                const int state_l = local_layers() + pi * 16 + k;
                const int mi = Q4LoopGpuWeights::mixer_index(l);
                if (mi >= 0) {
                    if (has_prev_l) flush_ms_hc();
                    launch_loop_mixer(pi, mi, d_hc_state_, d_loop_sp_, M);
                    has_prev_l = false;
                }
                bool next_flush = (k == 15) || (Q4LoopGpuWeights::mixer_index(l + 1) >= 0);
                run_ms_layer(loop_pass_layers_[(size_t)pi * 16u + (size_t)k], l, state_l, has_prev_l, next_flush);
                has_prev_l = true;
            }
            flush_ms_hc();
            if (p + 1 < loop_.num_passes) {
                l0_.d2d(d_loop_sp_, d_hc_state_, hc_bytes);
            }
        }

        for (int l = 28; l < cfg_.num_layers; ++l) {
            run_ms_layer(layers_[l], l, l, l > 28, l + 1 == cfg_.num_layers);
        }
    }

    // Final combine (the hop payload on a non-final pipeline stage) + Final Mixer + Batched LM Head across ALL M slots!
    if (pending_ar_ms) { enqueue_tp_allreduce(d_blk_out_, M); pending_ar_ms = false; }
    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_blk_out_, d_hc_inj_, H);
    if (ue_device_count_ && M <= max_decode_batch_) {
        ue_enqueue_popcount_clear();
    }
    if (!pp_back()) return;
    if (cfg_.has_mtp && tp_rank_ == 0) {
        for (int m = 0; m < M;) {
            const int n = span_size(m);
            void* slot_h = slots_[slot_ids[m]].mtp_h_save;
            if (slot_h) {
                void* src_m = static_cast<uint16_t*>(d_hc_state_) + (size_t)m * cfg_.hc_dim();
                l0_.d2d(slot_h, src_m, (size_t)n * cfg_.hc_dim() * 2);
            }
            m += n;
        }
    }
    launch_hc(final_mixer_, d_hc_state_, nullptr, nullptr, false, d_mixed_, nullptr, M, false, nullptr, nullptr, exact_m1);
    enqueue_lm_head(d_mixed_, M, /*use_shadow_draft=*/false, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)M * sizeof(int));
}

void Qwen4Engine::prepare_multi_slot_cl(const int* slot_ids, const int* positions, int M, bool compute_topk, bool verify) {
    check_not_poisoned();
    ue_reset_forward();
    pending_cl_ = nullptr;
    pending_graph_ = nullptr;
    if (mod_q4_ms_ != nullptr && !verify && !mrope_step_active_ &&
        (kv_sym(Q4KvQuant::Bf16) || kv_sym(Q4KvQuant::Int8)) && M >= 2 && M <= std::min(kMsRows, max_decode_batch_) &&
        tp_size_ == 1 && !pp_stage()) {
        (void)ms_registry_current();
    }
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && M >= 1 && M <= 32) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        // Graphs embed slot buffers, position-depth kernels and the vision/commit choice.
        MultiSlotGraphKey key{};
        key.M = static_cast<uint8_t>(M);
        key.flags = static_cast<uint8_t>((compute_topk ? 1u : 0u) | (verify ? 2u : 0u));
        key.gdn_state_dtype = static_cast<uint8_t>(gdn_state_dtype_);
        for (int m = 0; m < M; ++m) {
            key.slots[(size_t)m] = static_cast<uint8_t>(slot_ids[m]);
            key.buckets[(size_t)m] = static_cast<uint8_t>(depth_bucket(positions[m]));
        }
        auto graph = graph_multi_slot_.find(key);
        if (graph == graph_multi_slot_.end()) {
            make_room_for_graph(graph_multi_slot_, kMultiSlotGraphCacheSize);
            ze_command_list_handle_t cl = nullptr;
            try {
                cl = l0_.begin_record();
                enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk, verify);
                l0_.end_record(cl);
                graph = graph_multi_slot_.emplace(key, CachedGraph{cl, 0}).first;
            } catch (...) {
                l0_.abort_record();
                if (cl != nullptr) {
                    try { l0_.destroy_recorded(cl); } catch (...) {}
                }
                throw;
            }
        }
        pending_cl_ = graph->second.commands;
        pending_graph_ = &graph->second;
        return;
    }
    if (tp_size_ > 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t cl = nullptr;
        try {
            cl = l0_.begin_record();
            enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk, verify);
            l0_.end_record(cl);
        } catch (...) {
            l0_.abort_record();
            if (cl != nullptr) {
                try { l0_.destroy_recorded(cl); } catch (...) {}
            }
            transient_cl_ = nullptr;
            throw;
        }
        transient_cl_ = cl;
        pending_cl_ = transient_cl_;
        return;
    }
    enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk, verify);
    imm_dirty_ = true;
}

void Qwen4Engine::submit_prepared_multi_slot_cl() {
    check_not_poisoned();
    if (pending_cl_ != nullptr) {
        ze_command_list_handle_t cl = pending_cl_;
        CachedGraph* entry = pending_graph_;
        pending_cl_ = nullptr;
        pending_graph_ = nullptr;
        l0_.submit_recorded(cl);
        if (entry != nullptr) entry->last_submission = l0_.submit_seq_;
    }
}

void Qwen4Engine::submit_multi_slot_async(const int* slot_ids, const int* positions, int M, bool compute_topk, bool verify) {
    prepare_multi_slot_cl(slot_ids, positions, M, compute_topk, verify);
    submit_prepared_multi_slot_cl();
}

void Qwen4Engine::finish_multi_slot_sync(int M, int* out_next_tokens) {
    check_not_poisoned();
    if (transient_cl_ != nullptr) {
        l0_.sync_queue();
        l0_.destroy_recorded(transient_cl_);
        transient_cl_ = nullptr;
    } else if (imm_dirty_) {
        // Wait for the list that actually ran the batch before reading host output.
        l0_.sync();
        imm_dirty_ = false;
    } else {
        l0_.sync_queue();
    }
    ue_finish_forward(M, /*is_verify=*/false);
    topk_ready_ = true;
    if (out_next_tokens != nullptr && tp_size_ == 1) {
        for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Qwen4Engine::forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                                      int* out_next_tokens, bool compute_topk, bool verify) {
    check_not_poisoned();
    if (M <= 0 || M > max_decode_batch_)
        throw std::runtime_error("forward_slots_batch M must be in 1.." + std::to_string(max_decode_batch_));
    static const bool batch_stats = (std::getenv("XE_Q4_BATCH_STATS") != nullptr &&
                                     std::string(std::getenv("XE_Q4_BATCH_STATS")) == "1");
    if (batch_stats) {
        std::fprintf(stderr, "[q4-batch] multi_slot_step M=%d slots=", M);
        for (int m = 0; m < M; ++m) std::fprintf(stderr, "%s%d", m ? "," : "", slot_ids[m]);
        std::fprintf(stderr, " positions=");
        for (int m = 0; m < M; ++m) std::fprintf(stderr, "%s%d", m ? "," : "", positions[m]);
        std::fprintf(stderr, "\n");
    }
    for (int m = 0; m < M; ++m) {
        ensure_slot_kv_capacity(slot_ids[m], positions[m] + 1);
    }
    gather_multi_slot_host_inputs(slot_ids, tok_ids, positions, M, verify);
    auto t_ts0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) l0_.ts_begin();
    try {
        submit_multi_slot_async(slot_ids, positions, M, compute_topk, verify);
        finish_multi_slot_sync(M, out_next_tokens);
    } catch (...) {
        recover_multi_slot_on_error();
        throw;
    }
    if (l0_.ts_enabled_) {
        double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "MULTI M=%d pos0=%d ver=%d", M, positions[0], verify ? 1 : 0);
        l0_.ts_dump(tag, wms);
    }
}

void Qwen4TPGroup::init_slot_pool(int max_slots) {
    for (auto& rk : ranks_) rk->init_slot_pool(max_slots);
    if (!kv_unified() || tp_size_ <= 1) return;
    // Ranks need different bytes per token (rank 0 also holds the MTP KV), so one --kv-pool-mb gives them
    // different capacities and the smallest limits the group. Pages are created on demand: the surplus on
    // the other ranks is never allocated.
    int pooled_limit = ranks_[0]->kv_pool_capacity_tokens();
    for (const auto& rk : ranks_) pooled_limit = std::min(pooled_limit, rk->kv_pool_capacity_tokens());
    for (int r = 0; r < tp_size_; ++r) {
        std::fprintf(stderr, "[Qwen4-TP%d] KV pool rank %d holds ~%dK pooled tokens (group limit ~%dK)\n",
                     tp_size_, r, ranks_[(size_t)r]->kv_pool_capacity_tokens() / 1024, pooled_limit / 1024);
    }
}

void Qwen4TPGroup::select_slot(int slot_id) {
    for (auto& rk : ranks_) rk->select_slot(slot_id);
}

void Qwen4TPGroup::reset_slot(int slot_id) {
    flush_async_prefix_entry();
    for (auto& rk : ranks_) rk->reset_slot(slot_id);
}

void Qwen4TPGroup::forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                                       int* out_next_tokens, bool compute_topk, bool verify) {
    last_was_mtp_ = false;
    if (tp_size_ == 1) {
        ranks_[0]->forward_slots_batch(slot_ids, tok_ids, positions, M, out_next_tokens, compute_topk, verify);
        return;
    }
    if (M <= 0 || M > ranks_[0]->max_decode_batch_) {
        throw std::runtime_error("Qwen4TPGroup::forward_slots_batch M out of range");
    }
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->check_not_poisoned();
    }
    for (int r = 0; r < tp_size_; ++r) {
        for (int m = 0; m < M; ++m) ranks_[r]->ensure_slot_kv_capacity(slot_ids[m], positions[m] + 1);
    }
    try {
        ranks_[0]->gather_multi_slot_host_inputs(slot_ids, tok_ids, positions, M, verify);
        for (int r = 1; r < tp_size_; ++r) {
            ranks_[r]->active_stage_bank_ = ranks_[0]->active_stage_bank_;
            ranks_[r]->mrope_step_active_ = ranks_[0]->mrope_step_active_;
            ranks_[r]->mrope_pool_prev_ = ranks_[0]->mrope_pool_prev_;
        }
        // 2-phase prepare -> submit across all ranks: zero TP barrier spin during cold CL recording!
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->prepare_multi_slot_cl(slot_ids, positions, M, true, verify);
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->submit_prepared_multi_slot_cl();
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->finish_multi_slot_sync(M, nullptr);
        check_tp_errors();
    } catch (...) {
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->recover_multi_slot_on_error();
        throw;
    }

    merge_rank_topk(M, out_next_tokens);
}

PPCensus qwen4_pp_census(const std::string& model_dir) {
    PPCensus c;
    SafetensorsStore store;
    store.open_dir(model_dir);
    const std::string lp = "model.language_model.layers.";
    int L = 0;
    for (const auto& kv : store.tensors()) {
        if (kv.first.compare(0, lp.size(), lp) != 0) continue;
        L = std::max(L, std::atoi(kv.first.c_str() + lp.size()) + 1);
    }
    c.layer_bytes.assign((size_t)L, 0);
    c.expert_bytes.assign((size_t)L, 0);
    for (const auto& kv : store.tensors()) {
        if (kv.first.compare(0, lp.size(), lp) != 0) continue;
        const int l = std::atoi(kv.first.c_str() + lp.size());
        c.layer_bytes[(size_t)l] += kv.second.nbytes;
        if (kv.first.find(".mlp.experts.") != std::string::npos) c.expert_bytes[(size_t)l] += kv.second.nbytes;
    }
    // lm_head runs as per-row INT8 by default (half the BF16 file); the final mixer is small.
    if (store.has("lm_head.weight")) c.back_extra = store.get("lm_head.weight").nbytes / (env_flag_on("XE_BF16_LMH") ? 1 : 2);
    return c;
}

// =========================================================================
// Qwen4PPGroup Implementation (--pp N)
// =========================================================================
Qwen4PPGroup::Qwen4PPGroup(const std::vector<int>& device_indices, bool force_spirv, const std::string& kernel_dir,
                           const std::string& model_dir, const std::string& ngram_path, int max_seq, int max_batch,
                           Q4KvQuant kv_quant, const std::vector<int>& split, const MoeCacheOptions& moe_cache,
                           bool kv_unified, size_t kv_pool_bytes, int max_decode_batch)
    : pp_size_((int)device_indices.size()), max_seq_(max_seq), max_decode_batch_(std::clamp(max_decode_batch, 8, 32)) {
    if (pp_size_ < 2) throw std::runtime_error("Qwen4PPGroup requires >= 2 devices (--pp N with N >= 2)");
    for (size_t i = 0; i < device_indices.size(); ++i)
        for (size_t j = i + 1; j < device_indices.size(); ++j)
            if (device_indices[i] == device_indices[j]) throw std::runtime_error("Fail-closed: --pp stages need distinct devices (--devices)");

    // 1. Per-layer resident bytes and routed-expert bytes from the checkpoint headers (nothing is copied).
    const PPCensus census = qwen4_pp_census(model_dir);
    const std::vector<uint64_t>& layer_bytes = census.layer_bytes;
    const std::vector<uint64_t>& expert_bytes = census.expert_bytes;
    const uint64_t front_extra = census.front_extra, back_extra = census.back_extra;
    if ((int)layer_bytes.size() < pp_size_) throw std::runtime_error("Fail-closed: --pp " + std::to_string(pp_size_) + " exceeds the checkpoint's " + std::to_string(layer_bytes.size()) + " layers");
    // With the routed-expert cache on, experts live in host RAM and the VRAM slab is sized per stage: balance the rest.
    std::vector<uint64_t> w = layer_bytes;
    if (moe_cache.enabled) for (size_t l = 0; l < w.size(); ++l) w[l] -= expert_bytes[l];
    const int L = (int)layer_bytes.size();
    if (split.empty()) {
        bounds_ = pp_balanced_bounds(w, front_extra, back_extra, pp_size_);
    } else {
        if ((int)split.size() != pp_size_ - 1) throw std::runtime_error("Fail-closed: --pp-split needs " + std::to_string(pp_size_ - 1) + " layer index(es) for --pp " + std::to_string(pp_size_));
        bounds_.assign(1, 0);
        for (int s : split) bounds_.push_back(s);
        bounds_.push_back(L);
        for (int k = 0; k < pp_size_; ++k)
            if (bounds_[k + 1] <= bounds_[k]) throw std::runtime_error("Fail-closed: --pp-split must be strictly increasing and inside 1.." + std::to_string(L - 1));
    }
    uint64_t exp_total = 0;
    for (uint64_t e : expert_bytes) exp_total += e;
    for (int k = 0; k < pp_size_; ++k) {
        uint64_t b = 0;
        for (int l = bounds_[k]; l < bounds_[k + 1]; ++l) b += w[(size_t)l];
        if (k == 0) b += front_extra;
        if (k == pp_size_ - 1) b += back_extra;
        std::fprintf(stderr, "[Qwen4-PP%d] stage %d: layers [%d, %d) on device %d, %.2f GiB resident weights%s\n", pp_size_, k, bounds_[k],
                     bounds_[k + 1], device_indices[(size_t)k], (double)b / 1073741824.0, split.empty() ? " (auto split)" : "");
    }

    // 2. One shared L0 context, one runtime per device, P2P reachability.
    l0s_.resize((size_t)pp_size_);
    for (int s = 0; s < pp_size_; ++s) {
        l0s_[(size_t)s] = std::make_unique<L0Runtime>(device_indices[(size_t)s], s == 0 ? nullptr : l0s_[0]->context_);
        if (force_spirv) l0s_[(size_t)s]->force_spirv_ = true;
    }
    try {
    peer_p2p_ = true;
    for (int s = 0; s + 1 < pp_size_; ++s)
        if (!L0Runtime::can_access_peer(*l0s_[(size_t)s + 1], *l0s_[(size_t)s])) peer_p2p_ = false;
    if (env_flag_on("XE_PP_NO_P2P")) peer_p2p_ = false;
    std::fprintf(stderr, "[Qwen4-PP%d] hop path: %s\n", pp_size_, peer_p2p_ ? "P2P device-to-device copy" : "pinned-host bounce (no peer access)");

    // 3. Stage engines load in parallel, each from its own checkpoint mapping (it reads only its layers).
    ranks_.resize((size_t)pp_size_);
    std::vector<MoeCacheOptions> mo((size_t)pp_size_, moe_cache);
    if (moe_cache.enabled && moe_cache.host_gb > 0.0 && exp_total > 0) {
        for (int k = 0; k < pp_size_; ++k) {
            uint64_t eb = 0;
            for (int l = bounds_[k]; l < bounds_[k + 1]; ++l) eb += expert_bytes[(size_t)l];
            mo[(size_t)k].host_share = (double)eb / (double)exp_total;
            mo[(size_t)k].host_gb = moe_cache.host_gb * mo[(size_t)k].host_share;
        }
    }
    // With the routed-expert cache every stage sizes its pinned host mirror from MemAvailable, so the stages load one after
    // another and each sees the RAM the previous one pinned. Resident weights load in parallel.
    std::vector<std::thread> loaders;
    std::exception_ptr load_err = nullptr;
    std::mutex err_mu;
    auto load_stage = [&](int s) {
        try {
            ranks_[(size_t)s] = std::make_unique<Qwen4Engine>(*l0s_[(size_t)s], kernel_dir, model_dir, ngram_path, max_seq, max_batch,
                                                              0, 1, nullptr, mo[(size_t)s], Q4KvLayout::symmetric(kv_quant), bounds_[(size_t)s], bounds_[(size_t)s + 1],
                                                              kv_unified, kv_pool_bytes, max_decode_batch_);
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!load_err) load_err = std::current_exception();
        }
    };
    for (int s = 0; s < pp_size_; ++s) {
        if (moe_cache.enabled) { load_stage(s); if (load_err) break; }
        else loaders.emplace_back(load_stage, s);
    }
    for (auto& th : loaders) th.join();
    if (load_err) std::rethrow_exception(load_err);
    cfg_ = ranks_[0]->cfg_;
    max_decode_batch_ = ranks_[0]->max_decode_batch_;
    if (!ranks_.back()->pp_back() || bounds_.back() != cfg_.num_layers) {
        throw std::runtime_error("Fail-closed: --pp checkpoint layer count (" + std::to_string(bounds_.back()) +
                                 ") does not match config num_hidden_layers (" + std::to_string(cfg_.num_layers) + ")");
    }
    cfg_.has_mtp = false;
    for (auto& rk : ranks_) rk->use_graph_replay_ = false;

    // 4. Hop buffers: the source stage's hc_state must be resident on the next device for the peer copy.
    const size_t hop_max = (size_t)ranks_[0]->max_batch_ * (size_t)cfg_.hc_dim() * 2;
    if (peer_p2p_) {
        for (int s = 0; s + 1 < pp_size_; ++s)
            ze_check(zeContextMakeMemoryResident(l0s_[(size_t)s + 1]->context_, l0s_[(size_t)s + 1]->device_, ranks_[(size_t)s]->d_hc_state_, hop_max),
                     "zeContextMakeMemoryResident(pp hop source)");
    } else {
        h_hop_ = l0s_[0]->alloc_host(hop_max, 64);
    }
    {
        double mean1 = 0, min1 = 0, meanM = 0, minM = 0;
        const int Mbig = std::min(ranks_[0]->max_batch_, 512);
        bench_hop(1, 200, mean1, min1);
        bench_hop(Mbig, 50, meanM, minM);
        std::fprintf(stderr, "[Qwen4-PP%d] hop stage0->1: M=1 (%.1f KiB) mean %.1f us min %.1f us | M=%d (%.2f MiB) mean %.1f us min %.1f us\n",
                     pp_size_, (double)cfg_.hc_dim() * 2 / 1024.0, mean1, min1, Mbig, (double)Mbig * cfg_.hc_dim() * 2 / 1048576.0, meanM, minM);
    }
    } catch (...) {
        ranks_.clear();
        if (h_hop_ && !l0s_.empty() && l0s_[0]) {
            try {
                l0s_[0]->free_host(h_hop_);
            } catch (...) {
            }
            h_hop_ = nullptr;
        }
        for (int s = (int)l0s_.size() - 1; s >= 0; --s) l0s_[(size_t)s].reset();
        throw;
    }
}

Qwen4PPGroup::~Qwen4PPGroup() {
    ranks_.clear();
    for (int s = (int)l0s_.size() - 1; s >= 0; --s) l0s_[(size_t)s].reset();
    l0s_.clear();
}

// Stage `from` has finished its layers (its state is flushed); stage from+1 starts by taking that state. The copy is
// appended to the next stage's immediate list, so its layers follow on the same in-order list with no host round trip.
void Qwen4PPGroup::hop(int from, int M) {
    Qwen4Engine& a = *ranks_[(size_t)from];
    Qwen4Engine& b = *ranks_[(size_t)from + 1];
    const size_t bytes = (size_t)M * (size_t)cfg_.hc_dim() * 2;
    a.l0_.sync();
    if (peer_p2p_) {
        b.l0_.d2d(b.d_hc_state_, a.d_hc_state_, bytes);
    } else {
        a.l0_.d2h(h_hop_, a.d_hc_state_, bytes);
        a.l0_.sync();
        b.l0_.h2d(b.d_hc_state_, h_hop_, bytes);
    }
    ++hop_count_;
    static const bool stats = env_flag_on("XE_PP_HOP_STATS");
    if (stats) {
        const auto t0 = std::chrono::steady_clock::now();
        b.l0_.sync();
        hop_ms_total_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void Qwen4PPGroup::bench_hop(int M, int iters, double& mean_us, double& min_us) {
    const size_t bytes = (size_t)M * (size_t)cfg_.hc_dim() * 2;
    Qwen4Engine& a = *ranks_[0];
    Qwen4Engine& b = *ranks_[1];
    a.l0_.memset_zero(a.d_hc_state_, bytes);
    a.l0_.sync();
    double sum = 0, mn = 1e30;
    for (int i = -3; i < iters; ++i) {   // 3 warm-up copies
        const auto t0 = std::chrono::steady_clock::now();
        if (peer_p2p_) {
            b.l0_.d2d(b.d_hc_state_, a.d_hc_state_, bytes);
            b.l0_.sync();
        } else {
            a.l0_.d2h(h_hop_, a.d_hc_state_, bytes);
            a.l0_.sync();
            b.l0_.h2d(b.d_hc_state_, h_hop_, bytes);
            b.l0_.sync();
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (i >= 0) { sum += us; mn = std::min(mn, us); }
    }
    mean_us = sum / iters;
    min_us = mn;
}

void Qwen4PPGroup::reset_state() { flush_async_prefix_entry(); for (auto& rk : ranks_) rk->reset_state(); }

void Qwen4PPGroup::set_vision_context(const Qwen4VisionContext& ctx) {
    ranks_[0]->set_vision_context(ctx);
    for (size_t s = 1; s < ranks_.size(); ++s) {
        Qwen4VisionContext peer_ctx;
        peer_ctx.mrope_delta = ctx.mrope_delta;
        peer_ctx.rotary_tail = ctx.decode_tail();
        ranks_[s]->set_vision_context(peer_ctx);
    }
}

void Qwen4PPGroup::clear_vision_context() { for (auto& rk : ranks_) rk->clear_vision_context(); }

size_t Qwen4PPGroup::prefix_snapshot_bytes(int len, bool include_mtp) const {
    size_t bytes = (size_t)len * sizeof(int32_t);
    for (const auto& rk : ranks_) bytes += rk->rank_snapshot_bytes(len, include_mtp);
    return bytes;
}

std::shared_ptr<Q4PrefixEntry> Qwen4PPGroup::capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp) {
    auto entry = std::make_shared<Q4PrefixEntry>();
    entry->tokens = tokens;
    entry->has_mtp = false;
    entry->gdn_state_dtype = gdn_state_dtype();
    entry->ranks.resize(ranks_.size());
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs(ranks_.size());
    for (size_t s = 0; s < ranks_.size(); ++s) {
        ths.emplace_back([&, s]() {
            try { entry->ranks[s] = ranks_[s]->capture_rank_snapshot((int)tokens.size(), false); }
            catch (...) { errs[s] = std::current_exception(); }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    entry->recompute_bytes();
    (void)include_mtp;
    return entry;
}

void Qwen4PPGroup::restore_prefix_entry(const Q4PrefixEntry& entry) {
    flush_async_prefix_entry();
    if (entry.gdn_state_dtype != gdn_state_dtype()) {
        throw std::runtime_error(
            std::string("Fail-closed: Qwen4PPGroup::restore_prefix_entry GDN S_state dtype mismatch (entry=") +
            gdn_sstate_dtype_name(entry.gdn_state_dtype) + ", engine=" +
            gdn_sstate_dtype_name(gdn_state_dtype()) + ")");
    }
    if (entry.ranks.size() != ranks_.size()) throw std::runtime_error("Qwen4PPGroup::restore_prefix_entry: stage count mismatch");
    for (auto& rk : ranks_) rk->ensure_slot_kv_capacity(rk->active_slot_, (int)entry.tokens.size());
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs(ranks_.size());
    for (size_t s = 0; s < ranks_.size(); ++s) {
        ths.emplace_back([&, s]() {
            try { ranks_[s]->restore_rank_snapshot(entry.ranks[s], entry.tokens); }
            catch (...) { errs[s] = std::current_exception(); }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
}

std::shared_ptr<Q4PrefixEntry> Qwen4PPGroup::capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp) {
    if (len <= 0 || len >= (int)prompt.size()) throw std::runtime_error("capture_prefix_prefix: len must be a strict prefix length");
    return capture_prefix_entry(std::vector<int32_t>(prompt.begin(), prompt.begin() + len), include_mtp);
}

void Qwen4PPGroup::enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                              int split_len, std::vector<Qwen4ImageKey> images) {
    flush_async_prefix_entry();
    (void)include_mtp;
    const int len = (int)tokens.size();
    if (len <= 0 || len > max_seq_) return;
    bool all_ok = true;
    for (size_t s = 0; s < ranks_.size(); ++s) {
        if (!ranks_[s]->begin_async_rank_snapshot(len, false)) {
            all_ok = false;
            break;
        }
    }
    if (all_ok) {
        pending_group_snap_.active = true;
        pending_group_snap_.cache = &cache;
        pending_group_snap_.tokens = std::move(tokens);
        pending_group_snap_.include_mtp = false;
        pending_group_snap_.split_len = split_len;
        pending_group_snap_.images = std::move(images);
        return;
    }
    for (auto& rk : ranks_) rk->cancel_async_rank_snapshot();
    auto entry = capture_prefix_entry(tokens, false);
    entry->split_len = split_len;
    entry->images = std::move(images);
    cache.put(std::move(entry));
}

void Qwen4PPGroup::flush_async_prefix_entry() {
    if (!pending_group_snap_.active) return;
    auto st = std::move(pending_group_snap_);
    pending_group_snap_ = {};
    try {
        auto entry = std::make_shared<Q4PrefixEntry>();
        entry->tokens = std::move(st.tokens);
        entry->has_mtp = false;
        entry->gdn_state_dtype = gdn_state_dtype();
        entry->split_len = st.split_len;
        entry->images = std::move(st.images);
        entry->ranks.resize(ranks_.size());
        std::vector<std::thread> ths;
        std::vector<std::exception_ptr> errs(ranks_.size());
        for (size_t s = 0; s < ranks_.size(); ++s) {
            ths.emplace_back([&, s]() {
                try { entry->ranks[s] = ranks_[s]->finish_async_rank_snapshot(); }
                catch (...) { errs[s] = std::current_exception(); }
            });
        }
        for (auto& t : ths) t.join();
        for (auto& e : errs) if (e) std::rethrow_exception(e);
        entry->recompute_bytes();
        if (st.cache) st.cache->put(std::move(entry));
    } catch (...) {
        for (auto& rk : ranks_) rk->cancel_async_rank_snapshot();
    }
}

void Qwen4PPGroup::forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                 bool compute_lm_head, float* dump_last_logits, bool is_verify, bool compute_topk) {
    if (is_verify) throw std::runtime_error("Fail-closed: speculative verify rows are not supported with --pp");
    Qwen4Engine& front = *ranks_[0];
    Qwen4Engine& back = *ranks_.back();
    if (M < 1 || M > front.max_batch_) throw std::runtime_error("Qwen4PPGroup::forward_batch M out of range");
    if (positions[M - 1] >= max_seq_) throw std::runtime_error("Position exceeds max_seq");
    for (auto& rk : ranks_) rk->ensure_slot_kv_capacity(rk->active_slot_, positions[M - 1] + 1);
    // Host embedding + n-gram PLE gather happen once, on the first stage; the staging rows are copied to the others.
    front.gather_host_inputs(tok_ids, positions[0], M, /*commit_hist=*/true);
    for (size_t s = 1; s < ranks_.size(); ++s) ranks_[s]->copy_host_stage_from(front, M);
    const int bucket = front.depth_bucket(positions[M - 1]);
    size_t s = 0;
    try {
        for (; s < ranks_.size(); ++s) {
            Qwen4Engine& e = *ranks_[s];
            if (s > 0) hop((int)s - 1, M);
            const bool last = (s + 1 == ranks_.size());
            e.enqueue_step_body(M, bucket, last && compute_lm_head, false, compute_topk);
            if (last && compute_lm_head && dump_last_logits != nullptr) {
                void* last_lg = static_cast<float*>(e.d_logits_);
                e.l0_.d2h(dump_last_logits, last_lg, (size_t)cfg_.vocab_size * sizeof(float));
            }
        }
        back.l0_.sync();
    } catch (...) {
        for (auto& rk : ranks_) rk->recover_step_on_error(false);
        throw;
    }
    for (auto& rk : ranks_) rk->imm_dirty_ = false;
    back.topk_ready_ = compute_lm_head && compute_topk;
    if (compute_lm_head && out_next_tokens) out_next_tokens[0] = back.h_out_tok_[0];
}

void Qwen4PPGroup::init_slot_pool(int max_slots) { for (auto& rk : ranks_) rk->init_slot_pool(max_slots); }
void Qwen4PPGroup::select_slot(int slot_id) { for (auto& rk : ranks_) rk->select_slot(slot_id); }
void Qwen4PPGroup::reset_slot(int slot_id) { flush_async_prefix_entry(); for (auto& rk : ranks_) rk->reset_slot(slot_id); }

void Qwen4PPGroup::forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                                       int* out_next_tokens, bool compute_topk, bool verify) {
    Qwen4Engine& front = *ranks_[0];
    Qwen4Engine& back = *ranks_.back();
    if (M <= 0 || M > front.max_decode_batch_) throw std::runtime_error("forward_slots_batch M must be in 1.." + std::to_string(front.max_decode_batch_));
    for (auto& rk : ranks_) {
        for (int m = 0; m < M; ++m) rk->ensure_slot_kv_capacity(slot_ids[m], positions[m] + 1);
    }
    front.gather_multi_slot_host_inputs(slot_ids, tok_ids, positions, M, verify);
    for (size_t s = 1; s < ranks_.size(); ++s) ranks_[s]->copy_host_stage_from(front, M);
    try {
        for (size_t s = 0; s < ranks_.size(); ++s) {
            if (s > 0) hop((int)s - 1, M);
            ranks_[s]->enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk, verify);
        }
        back.l0_.sync();
    } catch (...) {
        for (auto& rk : ranks_) {
            try { rk->l0_.sync(); } catch (...) {}
            try {
                if (rk->d_router_cnt_) rk->l0_.memset_zero(rk->d_router_cnt_, 64);
                if (rk->d_moe_gu_cnt_) rk->l0_.memset_zero(rk->d_moe_gu_cnt_, rk->d_moe_gu_cnt_bytes_);
                if (rk->d_router_cnt_ || rk->d_moe_gu_cnt_) rk->l0_.sync();
            } catch (...) {}
        }
        throw;
    }
    for (auto& rk : ranks_) rk->imm_dirty_ = false;
    back.topk_ready_ = true;
    if (out_next_tokens) for (int i = 0; i < M; ++i) out_next_tokens[i] = back.h_out_tok_[i];
}

} // namespace xe2
