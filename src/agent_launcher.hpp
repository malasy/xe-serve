// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Thin coding-agent launcher: `xe-serve agent <harness>` (alias `launch`),
// `xe-serve env <harness>`, and `xe-serve stop`.
//
// Design:
// - Pure planning & sizing logic (auto max_seq from VRAM + weights + KV math,
//   capabilities parsing & fail-closed protocol checks, harness env/argv
//   construction) has zero GPU or socket side effects and is unit-tested on CPU.
// - Runtime helpers probe an existing server on 127.0.0.1:<port> via /health +
//   /v1/capabilities, optionally spawn a detached `xe-serve serve ... --idle-exit 15m`
//   tracked by `${XDG_RUNTIME_DIR:-/tmp}/xe-serve/agent-<port>.pid`, and launch the
//   chosen harness using environment variables and CLI flags only (no config file
//   writes unless `--sync` is explicitly passed for `pi` or `omp`).
#include "addons.hpp"
#include "json_mini.hpp"
#include "proto_common.hpp"
#include "qwen4_vision_residency.hpp"
#include "version.hpp"
#include "platform.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xe2::agent {

namespace fs = std::filesystem;

struct GpuInfo {
    std::string name;
    uint64_t vram_bytes = 0;
};

using ProbeGpusFn = std::function<std::vector<GpuInfo>()>;

// ---- Model KV & context-sizing math ---------------------------------------------------------

struct ModelKvSpec {
    std::string model_type = "qwen4_moe";
    int num_hidden_layers = 40;
    int num_full_attn_layers = 10;
    int num_kv_heads = 2;
    int head_dim = 256;
    int max_position_embeddings = 1048576;
    bool has_mtp = false;
    std::string kv_dtype = "bf16";
};

struct ContextSizingInput {
    uint64_t per_gpu_vram_bytes = 0;
    int tp_size = 1;
    int max_concurrent = 1;
    uint64_t total_weights_bytes = 0;
    ModelKvSpec kv;
    uint64_t vision_vram_bytes = 0; // Rank-0 vision encoder weights + scratch (~1.0 GiB when enabled; 0 when disabled)
    int loop_depth = 1;             // 1 = off; 2 or 3 = Looped-Qwen4 extra passes (+8.25 / +16.5 KiB/tok + fixed states)
};

struct ContextSizingResult {
    int max_seq = 32768;
    uint64_t kv_bytes_per_token = 0;
    uint64_t per_rank_weight_bytes = 0;
    uint64_t overhead_bytes = 0;
    uint64_t available_kv_bytes = 0;
    int raw_fit_tokens = 0;
    bool clamped_by_model_max = false;
};

inline const JsonVal& text_config_or_root(const JsonVal& root) {
    if (root.has("text_config") && root.at("text_config").type == JsonVal::Object) {
        return root.at("text_config");
    }
    return root;
}

inline int read_int_field(const JsonVal& a, const JsonVal& b, const char* key, int def) {
    if (a.has(key) && a.at(key).type == JsonVal::Number) return (int)a.at(key).as_int(def);
    if (b.has(key) && b.at(key).type == JsonVal::Number) return (int)b.at(key).as_int(def);
    return def;
}

inline ModelKvSpec parse_model_kv_spec(const JsonVal& root, const std::string& kv_dtype = "bf16") {
    ModelKvSpec s;
    s.kv_dtype = kv_dtype;
    const JsonVal& tc = text_config_or_root(root);

    std::string mt = proto::jget_str(root, "model_type");
    if (mt.empty()) mt = proto::jget_str(tc, "model_type");
    // Normalize HF config model_type spellings to xe-serve family names.
    if (mt == "qwen3_5_moe" || mt == "qwen3_5_moe_text" || mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4") {
        s.model_type = "qwen4_moe";
    } else if (mt == "qwen3_5" || mt == "qwen3_5_text" || mt == "qwen3_next") {
        s.model_type = "qwen3_5";
    } else if (mt == "gemma4" || mt == "gemma4_text") {
        s.model_type = "gemma4";
    } else if (mt == "inkling2_loop" || mt == "inkling2") {
        s.model_type = "inkling2_loop";
    } else if (!mt.empty()) {
        s.model_type = mt;
    }

    s.num_hidden_layers = std::max(1, read_int_field(tc, root, "num_hidden_layers", 40));
    const int num_heads = std::max(1, read_int_field(tc, root, "num_attention_heads", 16));
    const int hidden_size = std::max(1, read_int_field(tc, root, "hidden_size", 2048));
    s.num_kv_heads = std::max(1, read_int_field(tc, root, "num_key_value_heads", num_heads));
    s.head_dim = read_int_field(tc, root, "head_dim", hidden_size / num_heads);
    if (s.head_dim <= 0) s.head_dim = 128;

    if (s.model_type == "gemma4") {
        s.num_kv_heads = std::max(1, read_int_field(tc, root, "num_global_key_value_heads", s.num_kv_heads));
        s.head_dim = std::max(1, read_int_field(tc, root, "global_head_dim", s.head_dim));
    }

    // Count full-attention layers (linear / sliding layers have O(1) state w.r.t. max_seq).
    const JsonVal* ltypes = proto::jget(tc, "layer_types");
    if (!ltypes) ltypes = proto::jget(root, "layer_types");
    if (ltypes && ltypes->type == JsonVal::Array && !ltypes->arr.empty()) {
        int full_cnt = 0;
        for (const auto& item : ltypes->arr) {
            if (item.type == JsonVal::String &&
                (item.str == "full_attention" || item.str == "global_attention" || item.str == "qsa")) {
                ++full_cnt;
            }
        }
        s.num_full_attn_layers = std::max(1, full_cnt);
    } else {
        int interval = read_int_field(tc, root, "full_attention_interval", 0);
        if (interval > 1) {
            s.num_full_attn_layers = std::max(1, s.num_hidden_layers / interval);
        } else if (s.model_type == "inkling2_loop") {
            s.num_full_attn_layers = std::max(1, s.num_hidden_layers / 4);
        } else {
            s.num_full_attn_layers = s.num_hidden_layers;
        }
    }

    int mtp_layers = read_int_field(tc, root, "mtp_num_hidden_layers",
                                    read_int_field(tc, root, "num_nextn_predict_layers", 0));
    s.has_mtp = (mtp_layers > 0);

    int max_pos = read_int_field(tc, root, "max_position_embeddings", 0);
    // Honor rope_scaling / yarn factor when it extends the effective context window.
    const JsonVal* rs = proto::jget(tc, "rope_scaling");
    if (!rs) rs = proto::jget(root, "rope_scaling");
    if (rs && rs->type == JsonVal::Object) {
        const JsonVal* orig = proto::jget(*rs, "original_max_position_embeddings");
        const JsonVal* fac = proto::jget(*rs, "factor");
        if (orig && orig->type == JsonVal::Number && fac && fac->type == JsonVal::Number && fac->as_double(1.0) > 1.0) {
            int scaled = (int)std::llround((double)orig->as_int(0) * fac->as_double(1.0));
            if (scaled > max_pos) max_pos = scaled;
        }
    }
    if (max_pos <= 0) {
        max_pos = (s.model_type == "qwen4_moe") ? 1048576 : 262144;
    }
    s.max_position_embeddings = max_pos;
    return s;
}

inline uint64_t kv_bytes_per_token_rank0(const ModelKvSpec& kv, int tp_size, int max_concurrent) {
    const int tp = std::max(1, tp_size);
    const int slots = std::max(1, max_concurrent);
    const int hkv_local = std::max(1, kv.num_kv_heads / tp);
    const uint64_t d = (uint64_t)std::max(1, kv.head_dim);
    const uint64_t n_full = (uint64_t)std::max(1, kv.num_full_attn_layers);

    if (kv.model_type == "qwen4_moe") {
        // Matches src/qwen4_model.cpp:
        //   kv_per_qsa_local = max_seq * qsa_hkv_local * head_dim * 2 (K + V -> x2)
        //   kpool_bytes      = (max_seq / 4) * 128 * 2 = 64 B/tok per QSA layer
        //   mtp_layer (rank 0) = max_seq * num_kv_heads * head_dim * 2 * 2 + 64 B/tok
        //   d_idx_scores_    = 128 * (max_seq / 4) * 4 = 128 B/tok
        const uint64_t per_qsa = 2ULL * (uint64_t)hkv_local * d * 2ULL + 64ULL;
        const uint64_t main_kv = n_full * per_qsa * (uint64_t)slots;
        const uint64_t mtp_kv = kv.has_mtp ? (2ULL * (uint64_t)kv.num_kv_heads * d * 2ULL + 64ULL) : 0ULL;
        const uint64_t idx_scores = 128ULL;
        return main_kv + mtp_kv + idx_scores;
    }
    if (kv.model_type == "gemma4") {
        uint64_t per_layer = 2ULL * (uint64_t)hkv_local * d * 2ULL;
        if (kv.kv_dtype == "bf16-shared") {
            per_layer = (uint64_t)hkv_local * d * 2ULL;
        } else if (kv.kv_dtype == "int8-shared") {
            per_layer = (uint64_t)hkv_local * (d + 4ULL);
        }
        return n_full * per_layer * (uint64_t)slots;
    }
    if (kv.model_type == "inkling2_loop") {
        return n_full * 2ULL * 8ULL * 128ULL * 2ULL * (uint64_t)slots;
    }
    // Qwen3.5 / Qwen3.8 hybrid, Llama, Qwen3 dense: BF16 K + V on full-attention layers.
    return n_full * 2ULL * (uint64_t)hkv_local * d * 2ULL * (uint64_t)slots;
}

inline int snap_context_tokens(int raw_tokens) {
    if (raw_tokens <= 4096) return 4096;
    if (raw_tokens >= 1048576) return 1048576;
    if (raw_tokens >= 262144) return (raw_tokens / 65536) * 65536; // 256K, 320K, 384K, 448K, ..., 960K
    if (raw_tokens >= 65536) return (raw_tokens / 32768) * 32768;  // 64K, 96K, 128K, 160K, 192K, 224K
    if (raw_tokens >= 16384) return (raw_tokens / 8192) * 8192;    // 16K..56K
    return (raw_tokens / 4096) * 4096;
}

// Auto-computes the maximum safe --max-seq that fits in GPU VRAM up to the model's
// max_position_embeddings. Never applies an artificial 128K ceiling.
inline ContextSizingResult compute_auto_max_seq(const ContextSizingInput& in) {
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    ContextSizingResult r;
    const int tp = std::max(1, in.tp_size);
    const int slots = std::max(1, in.max_concurrent);

    // Per-rank weight footprint: in TP>1, embeddings/lm_head/norms/MTP stay replicated (~1.6 GiB)
    // while layer/expert weights shard evenly across TP ranks.
    if (tp <= 1) {
        r.per_rank_weight_bytes = in.total_weights_bytes;
    } else {
        const uint64_t replicated = std::min(in.total_weights_bytes, (uint64_t)(1.6 * (double)kGiB));
        r.per_rank_weight_bytes = replicated + (in.total_weights_bytes - replicated) / (uint64_t)tp;
    }

    // Fixed runtime overhead per rank (activations scratch, GDN recurrent states, driver headroom).
    const uint64_t min_overhead = (uint64_t)(1.25 * (double)kGiB);
    const uint64_t pct_overhead = (uint64_t)((double)in.per_gpu_vram_bytes * 0.05);
    const uint64_t loop_fixed = (in.kv.model_type == "qwen4_moe" && in.loop_depth > 1)
        ? addons::loop_fixed_bytes(in.loop_depth, 1024, tp) : 0ULL;
    const uint64_t loop_kv = (in.kv.model_type == "qwen4_moe" && in.loop_depth > 1)
        ? addons::loop_kv_bytes_per_token(in.loop_depth, tp) : 0ULL;
    r.overhead_bytes = std::max(min_overhead, pct_overhead) + in.vision_vram_bytes + loop_fixed;

    r.kv_bytes_per_token = std::max<uint64_t>(1, kv_bytes_per_token_rank0(in.kv, tp, slots) + loop_kv);

    const uint64_t fixed = r.per_rank_weight_bytes + r.overhead_bytes;
    if (in.per_gpu_vram_bytes > fixed) {
        r.available_kv_bytes = in.per_gpu_vram_bytes - fixed;
    } else {
        r.available_kv_bytes = 0;
    }

    const uint64_t raw64 = r.available_kv_bytes / r.kv_bytes_per_token;
    const int model_cap = (in.kv.max_position_embeddings > 0) ? in.kv.max_position_embeddings : 1048576;
    const int raw_clamped = (raw64 >= (uint64_t)model_cap) ? model_cap : (int)raw64;
    r.raw_fit_tokens = (raw64 > 2147483647ULL) ? 2147483647 : (int)raw64;
    r.clamped_by_model_max = (raw64 >= (uint64_t)model_cap);

    if (r.clamped_by_model_max) {
        r.max_seq = model_cap;
    } else {
        r.max_seq = std::min(model_cap, snap_context_tokens(raw_clamped));
    }
    if (r.max_seq < 4096) r.max_seq = 4096;
    return r;
}

struct InspectedModel {
    ModelKvSpec kv;
    uint64_t total_weights_bytes = 0;
    std::string default_name;
};

inline bool inspect_model_dir(const std::string& model_dir, const std::string& kv_dtype,
                              InspectedModel& out, std::string& err) {
    fs::path dir(model_dir);
    if (!fs::is_directory(dir)) {
        err = "Model directory does not exist: " + model_dir;
        return false;
    }
    fs::path cfg_path = dir / "config.json";
    if (!fs::is_regular_file(cfg_path)) {
        err = "Missing config.json in model directory: " + model_dir;
        return false;
    }
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        err = "Cannot open " + cfg_path.string();
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root;
    try {
        root = JsonParser::parse(raw);
    } catch (const std::exception& e) {
        err = "Failed to parse " + cfg_path.string() + ": " + e.what();
        return false;
    }
    out.kv = parse_model_kv_spec(root, kv_dtype);

    // Sum all *.safetensors files (following symlinks via fs::file_size for HF cache layouts).
    uint64_t total_bytes = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const std::string fn = entry.path().filename().string();
        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            std::error_code sec;
            uint64_t sz = fs::file_size(entry.path(), sec);
            if (!sec) total_bytes += sz;
        }
    }
    out.total_weights_bytes = total_bytes;

    // Derive clean default served model name from directory basename.
    std::string d = model_dir;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    size_t sl = d.find_last_of('/');
    out.default_name = (sl == std::string::npos) ? d : d.substr(sl + 1);
    return true;
}

// ---- Capabilities & fail-closed protocol checks ---------------------------------------------

struct ServerCapabilities {
    std::set<std::string> protocols;
    std::string model;
    std::string family;
    int max_seq = 0;
    int max_concurrent = 1;
    bool tools = false;
    bool reasoning = false;
    std::vector<std::string> reasoning_efforts;
    std::string default_reasoning_effort;
    bool prefix_cache = false;
    bool vision = false;
    int vision_vram_mib = 0;
    bool auth = false;
    std::string version;

    bool has_protocol(const std::string& p) const { return protocols.count(p) > 0; }
};

inline bool parse_capabilities(const std::string& json_body, ServerCapabilities& out, std::string& err) {
    JsonVal v;
    try {
        v = JsonParser::parse(json_body);
    } catch (const std::exception& e) {
        err = std::string("Invalid JSON from /v1/capabilities: ") + e.what();
        return false;
    }
    if (v.type != JsonVal::Object) {
        err = "/v1/capabilities response is not a JSON object";
        return false;
    }
    out = ServerCapabilities{};
    if (const JsonVal* ps = proto::jget(v, "protocols"); ps && ps->type == JsonVal::Array) {
        for (const auto& item : ps->arr) {
            if (item.type == JsonVal::String && !item.str.empty()) out.protocols.insert(item.str);
        }
    }
    out.model = proto::jget_str(v, "model");
    out.family = proto::jget_str(v, "family");
    if (const JsonVal* ms = proto::jget(v, "max_seq"); ms && ms->type == JsonVal::Number) out.max_seq = (int)ms->as_int(0);
    if (const JsonVal* mc = proto::jget(v, "max_concurrent"); mc && mc->type == JsonVal::Number) out.max_concurrent = (int)mc->as_int(1);
    if (const JsonVal* t = proto::jget(v, "tools"); t && t->type == JsonVal::Bool) out.tools = t->b;
    if (const JsonVal* r = proto::jget(v, "reasoning"); r && r->type == JsonVal::Bool) out.reasoning = r->b;
    if (const JsonVal* re = proto::jget(v, "reasoning_efforts"); re && re->type == JsonVal::Array) {
        for (const auto& item : re->arr) if (item.type == JsonVal::String) out.reasoning_efforts.push_back(item.str);
    }
    out.default_reasoning_effort = proto::jget_str(v, "default_reasoning_effort");
    if (const JsonVal* pc = proto::jget(v, "prefix_cache"); pc && pc->type == JsonVal::Bool) out.prefix_cache = pc->b;
    if (const JsonVal* vi = proto::jget(v, "vision"); vi && vi->type == JsonVal::Bool) out.vision = vi->b;
    if (const JsonVal* vm = proto::jget(v, "vision_vram_mib"); vm && vm->type == JsonVal::Number) out.vision_vram_mib = (int)vm->as_int(0);
    if (const JsonVal* au = proto::jget(v, "auth"); au && au->type == JsonVal::Bool) out.auth = au->b;
    out.version = proto::jget_str(v, "version");
    return true;
}

// ---- Harness registry & launch plan builder -------------------------------------------------

struct HarnessInfo {
    const char* name;
    const char* required_protocol; // "messages", "responses", or "chat"
    const char* binary;            // empty for print-only / env-only harnesses
    bool env_only;                 // true for `openai`
    bool print_only;               // true for `cline`
    bool supports_sync;            // true for `pi` and `omp`
    const char* description;
};

inline const std::vector<HarnessInfo>& harness_registry() {
    static const std::vector<HarnessInfo> kReg = {
        {"claude",   "messages",  "claude",   false, false, false, "Anthropic Messages API (/v1/messages)"},
        {"codex",    "responses", "codex",    false, false, false, "OpenAI Responses API (/v1/responses)"},
        {"opencode", "chat",      "opencode", false, false, false, "OpenAI Chat Completions (/v1/chat/completions)"},
        {"aider",    "chat",      "aider",    false, false, false, "OpenAI Chat Completions (/v1/chat/completions)"},
        {"pi",       "chat",      "pi",       false, false, true,  "OpenAI Chat Completions (use --sync for models.json)"},
        {"omp",      "chat",      "omp",      false, false, true,  "OpenAI Chat Completions (use --sync for models.json)"},
        {"droid",    "chat",      "droid",    false, false, false, "OpenAI Chat Completions (/v1/chat/completions)"},
        {"cline",    "chat",      "",         false, true,  false, "IDE extension (prints OpenAI-compatible settings)"},
        {"openai",   "chat",      "",         true,  false, false, "Generic OpenAI env exports (for `xe-serve env openai`)"},
    };
    return kReg;
}

inline const HarnessInfo* find_harness(const std::string& name) {
    const std::string key = proto::lower_ascii(name);
    for (const auto& h : harness_registry()) {
        if (key == h.name) return &h;
    }
    return nullptr;
}

inline bool check_protocol_compatibility(const ServerCapabilities& cap, const std::string& harness_name,
                                         std::string& err) {
    const HarnessInfo* h = find_harness(harness_name);
    if (!h) {
        err = "Unknown harness '" + harness_name + "'. Run 'xe-serve agent --list' to see supported harnesses.";
        return false;
    }
    if (!cap.has_protocol(h->required_protocol)) {
        std::string have;
        for (const auto& p : cap.protocols) {
            if (!have.empty()) have += ", ";
            have += p;
        }
        if (have.empty()) have = "(none reported)";
        err = "Running server does not advertise required protocol '" + std::string(h->required_protocol) +
              "' for harness '" + std::string(h->name) + "' (server protocols: " + have +
              "). Restart with a compatible xe-serve build.";
        return false;
    }
    return true;
}

inline std::string merge_no_proxy(const std::string& existing) {
    std::vector<std::string> items;
    bool has_127 = false;
    bool has_local = false;
    size_t pos = 0;
    while (pos < existing.size()) {
        size_t comma = existing.find(',', pos);
        std::string tok = proto::trim_ascii(comma == std::string::npos ? existing.substr(pos) : existing.substr(pos, comma - pos));
        if (!tok.empty()) {
            const std::string low = proto::lower_ascii(tok);
            if (low == "127.0.0.1") has_127 = true;
            if (low == "localhost") has_local = true;
            items.push_back(tok);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (!has_127) items.push_back("127.0.0.1");
    if (!has_local) items.push_back("localhost");
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ",";
        out += items[i];
    }
    return out;
}

struct LaunchConfig {
    std::string harness;
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_id;
    int max_seq = 32768;
    std::string api_key;           // empty -> uses local placeholder token for clients that require one
    bool prefix_cache = false;
    bool sync_config = false;
    std::string reasoning_effort;      // only honored for pi / omp
    std::string existing_no_proxy; // from caller environment
    std::vector<std::string> extra_args;
};

struct LaunchPlan {
    std::string harness;
    std::string required_protocol;
    bool print_only = false;
    std::vector<std::pair<std::string, std::string>> set_env;
    std::vector<std::string> unset_env;
    std::vector<std::string> argv;
    std::string instructions;
};

inline bool has_flag(const std::vector<std::string>& args, const std::string& flag) {
    for (const auto& a : args) {
        if (a == flag || a.rfind(flag + "=", 0) == 0) return true;
    }
    return false;
}

inline std::string format_cline_settings(const LaunchConfig& cfg) {
    const std::string base_v1 = "http://" + cfg.host + ":" + std::to_string(cfg.port) + "/v1";
    const std::string key = cfg.api_key.empty() ? "xe-serve-local" : cfg.api_key;
    std::ostringstream oss;
    oss << "Cline (VS Code / JetBrains) settings for xe-serve:\n"
        << "  API Provider:          OpenAI Compatible\n"
        << "  Base URL:              " << base_v1 << "\n"
        << "  API Key:               " << key << "\n"
        << "  Model ID:              " << cfg.model_id << "\n"
        << "  Context Window:        " << cfg.max_seq << "\n"
        << "  Supports Images:       false\n"
        << "  Supports Prompt Cache: " << (cfg.prefix_cache ? "true" : "false") << "\n";
    return oss.str();
}

// Pure plan builder: computes exact env updates, env unsets, argv, and instructions.
inline bool build_launch_plan(const LaunchConfig& cfg, LaunchPlan& out, std::string& err, bool for_env_cmd = false) {
    const HarnessInfo* h = find_harness(cfg.harness);
    if (!h) {
        err = "Unknown harness '" + cfg.harness + "'. Run 'xe-serve agent --list' to see supported harnesses.";
        return false;
    }
    if (h->env_only && !for_env_cmd) {
        err = "'openai' is an env-only target; use 'xe-serve env openai'";
        return false;
    }
    if (cfg.sync_config && !h->supports_sync) {
        err = "--sync is only supported for 'pi' and 'omp' (other harnesses use env/flags only)";
        return false;
    }

    out = LaunchPlan{};
    out.harness = h->name;
    out.required_protocol = h->required_protocol;
    out.print_only = h->print_only;

    const std::string base_root = "http://" + cfg.host + ":" + std::to_string(cfg.port);
    const std::string base_v1 = base_root + "/v1";
    const std::string token = cfg.api_key.empty() ? "xe-serve-local" : cfg.api_key;
    const std::string no_proxy = merge_no_proxy(cfg.existing_no_proxy);
    const int max_seq = std::max(4096, cfg.max_seq);

    out.set_env.emplace_back("NO_PROXY", no_proxy);
    out.set_env.emplace_back("no_proxy", no_proxy);

    if (out.harness == "claude") {
        // Unset ANTHROPIC_API_KEY so Claude Code uses ANTHROPIC_AUTH_TOKEN against the local server
        // without triggering auth-source conflict warnings or hitting remote billing.
        out.unset_env.push_back("ANTHROPIC_API_KEY");
        out.set_env.emplace_back("ANTHROPIC_BASE_URL", base_root);
        out.set_env.emplace_back("ANTHROPIC_AUTH_TOKEN", token);
        out.set_env.emplace_back("ANTHROPIC_MODEL", cfg.model_id);
        out.set_env.emplace_back("ANTHROPIC_DEFAULT_SONNET_MODEL", cfg.model_id);
        out.set_env.emplace_back("ANTHROPIC_DEFAULT_OPUS_MODEL", cfg.model_id);
        out.set_env.emplace_back("ANTHROPIC_DEFAULT_HAIKU_MODEL", cfg.model_id);
        out.set_env.emplace_back("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
        out.argv.push_back("claude");
        if (!cfg.model_id.empty() && !has_flag(cfg.extra_args, "--model")) {
            out.argv.push_back("--model");
            out.argv.push_back(cfg.model_id);
        }
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "codex") {
        const int auto_compact = (int)std::max<int64_t>(2048, ((int64_t)max_seq * 85) / 100);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.set_env.emplace_back("XE_SERVE_API_KEY", token);
        out.argv.push_back("codex");
        auto push_c = [&](const std::string& kv) {
            out.argv.push_back("-c");
            out.argv.push_back(kv);
        };
        push_c("model_provider=\"xe-serve\"");
        push_c("model_providers.xe-serve.name=\"xe-serve\"");
        push_c("model_providers.xe-serve.base_url=" + json_escape(base_v1));
        push_c("model_providers.xe-serve.wire_api=\"responses\"");
        push_c("model_providers.xe-serve.env_key=\"XE_SERVE_API_KEY\"");
        push_c("model=" + json_escape(cfg.model_id));
        push_c("model_context_window=" + std::to_string(max_seq));
        push_c("model_auto_compact_token_limit=" + std::to_string(auto_compact));
        push_c("web_search=\"disabled\"");
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "opencode") {
        const int max_out = std::min(32768, std::max(4096, max_seq / 4));
        const std::string oc_cfg =
            "{\"provider\":{\"xe-serve\":{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"xe-serve\","
            "\"options\":{\"baseURL\":" + json_escape(base_v1) + ",\"apiKey\":" + json_escape(token) +
            "},\"models\":{" + json_escape(cfg.model_id) + ":{\"name\":" + json_escape(cfg.model_id) +
            ",\"limit\":{\"context\":" + std::to_string(max_seq) + ",\"output\":" + std::to_string(max_out) +
            "}}}}},\"model\":" + json_escape("xe-serve/" + cfg.model_id) + "}";
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.set_env.emplace_back("OPENCODE_CONFIG_CONTENT", oc_cfg);
        out.argv.push_back("opencode");
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "aider") {
        out.set_env.emplace_back("OPENAI_API_BASE", base_v1);
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.argv.push_back("aider");
        if (!cfg.model_id.empty() && !has_flag(cfg.extra_args, "--model")) {
            out.argv.push_back("--model");
            out.argv.push_back("openai/" + cfg.model_id);
        }
        if (!has_flag(cfg.extra_args, "--openai-api-base")) {
            out.argv.push_back("--openai-api-base");
            out.argv.push_back(base_v1);
        }
        if (!has_flag(cfg.extra_args, "--openai-api-key")) {
            out.argv.push_back("--openai-api-key");
            out.argv.push_back(token);
        }
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "pi" || out.harness == "omp") {
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.argv.push_back(out.harness);
        if (cfg.sync_config && !has_flag(cfg.extra_args, "--provider")) {
            out.argv.push_back("--provider");
            out.argv.push_back("xe-serve");
        }
        if (!cfg.model_id.empty() && !has_flag(cfg.extra_args, "--model")) {
            out.argv.push_back("--model");
            out.argv.push_back(cfg.model_id);
        }
        if (!cfg.reasoning_effort.empty() && !has_flag(cfg.extra_args, "--thinking")) {
            out.argv.push_back("--thinking");
            out.argv.push_back(cfg.reasoning_effort);
        }
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "droid") {
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.argv.push_back("droid");
        if (!cfg.model_id.empty() && !has_flag(cfg.extra_args, "--model")) {
            out.argv.push_back("--model");
            out.argv.push_back(cfg.model_id);
        }
        for (const auto& a : cfg.extra_args) out.argv.push_back(a);
    } else if (out.harness == "cline") {
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        out.set_env.emplace_back("OPENAI_MODEL", cfg.model_id);
        out.instructions = format_cline_settings(cfg);
    } else if (out.harness == "openai") {
        out.set_env.emplace_back("OPENAI_BASE_URL", base_v1);
        out.set_env.emplace_back("OPENAI_API_BASE", base_v1);
        out.set_env.emplace_back("OPENAI_API_KEY", token);
        if (!cfg.model_id.empty()) out.set_env.emplace_back("OPENAI_MODEL", cfg.model_id);
    }
    return true;
}

inline std::string format_env_exports(const LaunchPlan& plan) {
    std::ostringstream oss;
    for (const auto& u : plan.unset_env) {
        oss << xep::shell_unset_cmd(u);
    }
    for (const auto& kv : plan.set_env) {
        oss << xep::shell_set_cmd(kv.first, kv.second);
    }
    if (!plan.instructions.empty()) {
        std::istringstream iss(plan.instructions);
        std::string line;
        while (std::getline(iss, line)) {
            oss << "# " << line << "\n";
        }
    }
    return oss.str();
}

// ---- Optional --sync writer for pi / omp ----------------------------------------------------

inline bool sync_agent_models_json(const std::string& harness, const std::string& base_v1,
                                   const std::string& api_key, const std::string& model_id,
                                   int max_seq, std::string& out_path, std::string& err,
                                   const std::string& home_override = "",
                                   bool reasoning = true, bool vision = false) {
    if (harness != "pi" && harness != "omp") {
        err = "--sync is only supported for 'pi' and 'omp'";
        return false;
    }
    std::string home = home_override;
    if (home.empty()) {
        home = xep::home_dir();
        if (home.empty()) { err = "home directory is not set; cannot locate " + harness + " config"; return false; }
    }
    fs::path dir = fs::path(home) / ("." + harness) / "agent";
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) { err = "Cannot create directory " + dir.string() + ": " + ec.message(); return false; }

    fs::path file = dir / "models.json";
    JsonVal root = proto::jv_obj();
    if (fs::is_regular_file(file)) {
        std::ifstream ifs(file);
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (!proto::is_all_ws(raw)) {
            try {
                JsonVal parsed = JsonParser::parse(raw);
                if (parsed.type == JsonVal::Object) root = std::move(parsed);
            } catch (const std::exception& e) {
                err = "Existing " + file.string() + " is not valid JSON: " + e.what();
                return false;
            }
        }
    }
    if (!root.has("providers") || root.at("providers").type != JsonVal::Object) {
        root.obj["providers"] = proto::jv_obj();
    }
    JsonVal m = proto::jv_obj();
    m.obj["id"] = proto::jv_str(model_id);
    m.obj["name"] = proto::jv_str(model_id);
    JsonVal inp = proto::jv_arr();
    inp.arr.push_back(proto::jv_str("text"));
    if (vision) inp.arr.push_back(proto::jv_str("image"));
    m.obj["input"] = std::move(inp);
    m.obj["supportsTools"] = proto::jv_bool(true);
    m.obj["reasoning"] = proto::jv_bool(reasoning);
    if (reasoning) {
        JsonVal tmap = proto::jv_obj();
        tmap.obj["off"] = proto::jv_str("off");
        tmap.obj["low"] = proto::jv_str("low");
        tmap.obj["medium"] = proto::jv_str("high");
        tmap.obj["high"] = proto::jv_str("high");
        tmap.obj["xhigh"] = proto::jv_str("xhigh");
        tmap.obj["max"] = proto::jv_str("xhigh");
        m.obj["thinkingLevelMap"] = std::move(tmap);
    }
    JsonVal compat = proto::jv_obj();
    compat.obj["supportsDeveloperRole"] = proto::jv_bool(false);
    m.obj["compat"] = std::move(compat);
    m.obj["contextWindow"] = proto::jv_int(std::max(4096, max_seq));
    m.obj["maxTokens"] = proto::jv_int(std::min(131072, std::max(8192, max_seq / 2)));
    JsonVal models = proto::jv_arr();
    models.arr.push_back(std::move(m));

    JsonVal prov = proto::jv_obj();
    prov.obj["baseUrl"] = proto::jv_str(base_v1);
    prov.obj["api"] = proto::jv_str("openai-completions");
    prov.obj["apiKey"] = proto::jv_str(api_key.empty() ? "xe-serve-local" : api_key);
    prov.obj["models"] = std::move(models);
    root.obj["providers"].obj["xe-serve"] = std::move(prov);

    fs::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) { err = "Cannot write " + tmp.string(); return false; }
        ofs << json_stringify(root) << "\n";
    }
    if (!xep::replace_file(tmp.string(), file.string())) {
        err = "Failed to replace " + file.string() + ": " + std::strerror(errno);
        return false;
    }
    out_path = file.string();
    return true;
}

// ---- Runtime helpers: pidfiles, local HTTP probe, detached serve spawn ----------------------

inline std::string runtime_dir() {
    return xep::runtime_dir();
}

inline std::string pidfile_path(int port) {
    return runtime_dir() + "/agent-" + std::to_string(port) + ".pid";
}

inline std::string logfile_path(int port) {
    return runtime_dir() + "/agent-" + std::to_string(port) + ".log";
}

// Minimal blocking HTTP/1.1 GET against a loopback IPv4 host (no external curl dependency).
inline bool http_get_local(const std::string& host, int port, const std::string& path,
                           const std::string& api_key, int& out_status, std::string& out_body,
                           int timeout_ms = 2000) {
    out_status = 0;
    out_body.clear();
    if (!xep::net_init()) return false;
    const std::string ip = (host == "localhost") ? "127.0.0.1" : host;
    xep::sock_t fd = xep::net_socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;

    xep::net_set_nonblocking(fd, true);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (xep::net_pton_v4(ip.c_str(), &addr.sin_addr) != 1) {
        xep::net_close(fd);
        return false;
    }

    int rc = xep::net_connect(fd, (sockaddr*)&addr, (int)sizeof(addr));
    if (rc < 0) {
        if (errno != EINPROGRESS && errno != EAGAIN) { xep::net_close(fd); return false; }
        xep::pollfd pfd{fd, POLLOUT, 0};
        if (xep::net_poll(&pfd, 1, timeout_ms) <= 0) { xep::net_close(fd); return false; }
        int so_err = 0;
        if (xep::net_get_int_opt(fd, SOL_SOCKET, SO_ERROR, &so_err) != 0 || so_err != 0) {
            xep::net_close(fd);
            return false;
        }
    }
    xep::net_set_nonblocking(fd, false);
    xep::net_set_timeout(fd, SO_RCVTIMEO, timeout_ms);
    xep::net_set_timeout(fd, SO_SNDTIMEO, timeout_ms);

    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
                      "\r\nConnection: close\r\n";
    if (!api_key.empty()) req += "Authorization: Bearer " + api_key + "\r\n";
    req += "\r\n";

    size_t sent = 0;
    while (sent < req.size()) {
        long long n = xep::net_send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) { xep::net_close(fd); return false; }
        sent += (size_t)n;
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        long long n = xep::net_recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw.append(buf, (size_t)n);
            if (raw.size() > 1024 * 1024) break;
        } else {
            break;
        }
    }
    xep::net_close(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return false;
    size_t sp1 = raw.find(' ');
    if (sp1 == std::string::npos || sp1 > hdr_end) return false;
    out_status = std::atoi(raw.c_str() + sp1 + 1);
    out_body = raw.substr(hdr_end + 4);
    return out_status > 0;
}

inline bool pid_looks_like_xe_serve(pid_t pid) {
    if (pid <= 1) return false;
    if (!xep::process_alive(pid)) return false;
    return xep::process_image_contains(pid, "xe-serve");
}

inline std::string resolve_self_exe(const char* argv0) {
    std::string exe = xep::self_exe_path();
    if (!exe.empty()) return exe;
    return argv0 ? std::string(argv0) : std::string(xep::kExeName);
}

inline void print_harness_list() {
    std::printf("Supported coding-agent harnesses:\n");
    for (const auto& h : harness_registry()) {
        std::printf("  %-10s  protocol=%-10s  %s\n", h.name, h.required_protocol, h.description);
    }
    std::printf("\nExamples:\n"
                "  xe-serve agent claude --model /path/to/model\n"
                "  xe-serve agent codex  --model /path/to/model\n"
                "  xe-serve agent cline  --port 8000\n"
                "  %s\n"
                "  xe-serve stop --port 8000\n",
                xep::shell_eval_hint());
}

inline int run_stop_subcommand(int argc, char** argv) {
    int port = 8000;
    bool stop_all = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::printf("Usage: xe-serve stop [--port 8000] [--all]\n");
            return 0;
        } else if (a == "--all") {
            stop_all = true;
        } else if (a == "--port") {
            if (i + 1 >= argc) { std::fprintf(stderr, "Error: Missing value for --port\n"); return 1; }
            port = std::stoi(argv[++i]);
        } else {
            std::fprintf(stderr, "Error: Unknown flag for stop: %s\n", a.c_str());
            return 1;
        }
    }

    std::vector<fs::path> pidfiles;
    if (stop_all) {
        std::error_code ec;
        fs::path rd(runtime_dir());
        if (fs::is_directory(rd, ec)) {
            for (const auto& entry : fs::directory_iterator(rd, ec)) {
                const std::string fn = entry.path().filename().string();
                if (fn.rfind("agent-", 0) == 0 && fn.size() > 10 && fn.compare(fn.size() - 4, 4, ".pid") == 0) {
                    pidfiles.push_back(entry.path());
                }
            }
        }
    } else {
        pidfiles.push_back(fs::path(pidfile_path(port)));
    }

    int stopped = 0;
    for (const auto& pf : pidfiles) {
        if (!fs::is_regular_file(pf)) {
            if (!stop_all) {
                std::fprintf(stderr, "[xe-serve] No managed agent server pidfile found at %s\n", pf.string().c_str());
                return 1;
            }
            continue;
        }
        std::ifstream ifs(pf);
        long long pid_ll = 0;
        ifs >> pid_ll;
        pid_t pid = (pid_t)pid_ll;
        if (pid <= 1 || !pid_looks_like_xe_serve(pid)) {
            std::error_code ec;
            fs::remove(pf, ec);
            if (!stop_all) {
                std::fprintf(stderr, "[xe-serve] Stale pidfile removed (%s)\n", pf.string().c_str());
                return 0;
            }
            continue;
        }
        xep::process_terminate(pid);
        bool dead = false;
        for (int t = 0; t < 50; ++t) {
            if (!xep::process_alive(pid)) { dead = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::error_code ec;
        fs::remove(pf, ec);
        std::printf("[xe-serve] Stopped server pid=%lld (%s)%s\n",
                    (long long)pid, pf.filename().string().c_str(), dead ? "" : " (terminate sent, still shutting down)");
        ++stopped;
    }
    if (stop_all && stopped == 0) {
        std::printf("[xe-serve] No managed agent servers running.\n");
    }
    return 0;
}

inline int run_agent_or_env_subcommand(int argc, char** argv, bool env_only_mode, ProbeGpusFn probe_gpus) {
    if (argc < 3) {
        print_harness_list();
        return 1;
    }
    std::string harness;
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_dir;
    std::string served_model_name;
    std::string kernels_dir;
    std::string kv_dtype = "bf16";
    std::string api_key;
    std::string idle_exit = "15m";
    std::string devices_csv;
    bool want_dflash = false;
    std::string dflash_dir;
    std::string dflash_vocab_map;
    std::string dflash2_dir;
    std::string ngram_table;
    bool want_loop = false;
    std::string loop_dir;
    int loop_depth = 0;
    std::string vision_path;
    bool no_vision = false;
    std::string vision_residency_arg; // --vision-residency <vram|ram>; the server reads XE_VISION_RESIDENCY itself
    bool vision_residency_flag = false;
    std::string reasoning_effort;
    int max_seq_override = 0;
    int tp_size = 0;
    int device_idx = 0;
    int max_concurrent = 1;
    int dflash_k = 0;
    int mtp_k = 0;
    int64_t prefix_cache_mb = -1;
    bool keep_running = false;
    bool sync_config = false;
    bool dry_run = false;
    bool no_think = false;
    bool no_prefix_cache = false;
    std::vector<std::string> extra_args;

    if (const char* env_key = std::getenv("XE_SERVE_API_KEY"); env_key && env_key[0] != '\0') api_key = env_key;
    if (const char* env_mod = std::getenv("XE_SERVE_MODEL"); env_mod && env_mod[0] != '\0') model_dir = env_mod;

    auto next_val = [&](const std::string& flag, int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
    };

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") {
            for (int j = i + 1; j < argc; ++j) extra_args.push_back(argv[j]);
            break;
        }
        if (a == "--list" || a == "-l") { print_harness_list(); return 0; }
        if (a == "--help" || a == "-h") {
            std::printf("Usage:\n"
                        "  xe-serve agent <harness> [--model <dir>] [--host 127.0.0.1] [--port 8000]\n"
                        "           [--max-seq N] [--tp N] [--devices csv] [--device N] [--max-concurrent N]\n"
                        "           [--served-model-name <id>] [--api-key <key>] [--idle-exit 15m | --keep]\n"
                        "           [--sync] [--dry-run] [-- <harness args...>]\n"
                        "           [--vision <file_or_dir> | --no-vision] [--vision-residency vram|ram]\n"
                        "  xe-serve env <harness|openai> [--host 127.0.0.1] [--port 8000] [--api-key <key>]\n"
                        "  xe-serve stop [--port 8000] [--all]\n\n");
            print_harness_list();
            return 0;
        }
        if (harness.empty() && a.rfind("-", 0) != 0) { harness = a; continue; }
        if (a == "--host") host = next_val(a, i);
        else if (a == "--port") port = std::stoi(next_val(a, i));
        else if (a == "--model") model_dir = next_val(a, i);
        else if (a == "--served-model-name") served_model_name = next_val(a, i);
        else if (a == "--kernels") kernels_dir = next_val(a, i);
        else if (a == "--kv-dtype") kv_dtype = next_val(a, i);
        else if (a == "--max-seq") max_seq_override = std::stoi(next_val(a, i));
        else if (a == "--tp") tp_size = std::stoi(next_val(a, i));
        else if (a == "--devices") devices_csv = next_val(a, i);
        else if (a == "--device") device_idx = std::stoi(next_val(a, i));
        else if (a == "--max-concurrent") max_concurrent = std::stoi(next_val(a, i));
        else if (a == "--api-key") api_key = next_val(a, i);
        else if (a == "--idle-exit") idle_exit = next_val(a, i);
        else if (a == "--keep") keep_running = true;
        else if (a == "--sync") sync_config = true;
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--no-think") { no_think = true; reasoning_effort = "off"; }
        else if (a == "--reasoning-effort" || a == "--thinking") {
            reasoning_effort = next_val(a, i);
            if (proto::lower_ascii(reasoning_effort) == "off" || proto::lower_ascii(reasoning_effort) == "none") no_think = true;
        }
        else if (a == "--loop" || a == "--loop-adapter") {
            want_loop = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') loop_dir = argv[++i];
        }
        else if (a == "--loop-depth") loop_depth = std::stoi(next_val(a, i));
        else if (a == "--vision") vision_path = next_val(a, i);
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--vision-residency") { vision_residency_flag = true; vision_residency_arg = next_val(a, i); }
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
        else if (a == "--prefix-cache-mb") prefix_cache_mb = std::stoll(next_val(a, i));
        else if (a == "--dflash" || a == "--dflash-model") {
            want_dflash = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') dflash_dir = argv[++i];
        }
        else if (a == "--dflash-k") dflash_k = std::stoi(next_val(a, i));
        else if (a == "--dflash-vocab-map") dflash_vocab_map = next_val(a, i);
        else if (a == "--dflash2") dflash2_dir = next_val(a, i);
        else if (a == "--ngram-table") ngram_table = next_val(a, i);
        else if (a == "--mtp-k") mtp_k = std::stoi(next_val(a, i));
        else {
            // Forward unknown flags directly to the harness CLI.
            extra_args.push_back(a);
        }
    }

    if (!vision_path.empty() && no_vision) {
        std::fprintf(stderr, "Error: --vision and --no-vision cannot both be specified\n");
        return 1;
    }
    if (vision_residency_flag) {
        // Reject here, before a server or a harness is spawned. The server applies the same checks.
        if (no_vision) {
            std::fprintf(stderr, "Error: --vision-residency and --no-vision cannot both be specified\n");
            return 1;
        }
        (void)xe2::parse_vision_residency(vision_residency_arg, "--vision-residency");
    }
    if (harness.empty()) { print_harness_list(); return 1; }
    const HarnessInfo* hinfo = find_harness(harness);
    if (!hinfo) {
        std::fprintf(stderr, "Error: Unknown harness '%s'. Run 'xe-serve agent --list'.\n", harness.c_str());
        return 1;
    }
    if (hinfo->env_only && !env_only_mode) {
        std::fprintf(stderr, "Error: 'openai' is an env-only target. Use 'xe-serve env openai'.\n");
        return 1;
    }
    if (sync_config && !hinfo->supports_sync) {
        std::fprintf(stderr, "Error: --sync is only supported for 'pi' and 'omp'.\n");
        return 1;
    }
    if (!keep_running) {
        double idle_s = 0.0;
        std::string derr;
        if (!proto::parse_duration_seconds(idle_exit, idle_s, derr)) {
            std::fprintf(stderr, "Error: --idle-exit %s\n", derr.c_str());
            return 1;
        }
    }

    // Step 1: Probe whether a server is already running on host:port.
    int health_status = 0;
    std::string health_body;
    const bool server_up = http_get_local(host, port, "/health", "", health_status, health_body, 1500) &&
                           health_status == 200;

    ServerCapabilities cap;
    bool have_cap = false;

    if (server_up) {
        int cap_status = 0;
        std::string cap_body;
        if (!http_get_local(host, port, "/v1/capabilities", api_key, cap_status, cap_body, 2000)) {
            std::fprintf(stderr, "Error: Server on %s:%d answered /health but failed on /v1/capabilities.\n", host.c_str(), port);
            return 1;
        }
        if (cap_status == 401) {
            std::fprintf(stderr, "Error: Server on %s:%d requires authentication (HTTP 401). Pass --api-key or set XE_SERVE_API_KEY.\n",
                         host.c_str(), port);
            return 1;
        }
        if (cap_status != 200) {
            std::fprintf(stderr,
                         "Error: Running server on %s:%d does not support /v1/capabilities (HTTP %d); "
                         "cannot verify required protocol '%s' (failing closed).\n",
                         host.c_str(), port, cap_status, hinfo->required_protocol);
            return 1;
        }
        std::string perr;
        if (!parse_capabilities(cap_body, cap, perr)) {
            std::fprintf(stderr, "Error: %s\n", perr.c_str());
            return 1;
        }
        std::string cerr;
        if (!check_protocol_compatibility(cap, hinfo->name, cerr)) {
            std::fprintf(stderr, "Error: %s\n", cerr.c_str());
            return 1;
        }
        have_cap = true;
    } else if (env_only_mode) {
        // Offline `xe-serve env`: allow explicit --served-model-name or --model, else error clearly.
        if (served_model_name.empty() && model_dir.empty()) {
            std::fprintf(stderr,
                         "Error: No xe-serve instance listening on %s:%d. Start one first or pass --served-model-name <id> / --model <dir>.\n",
                         host.c_str(), port);
            return 1;
        }
        cap.model = served_model_name;
        if (!model_dir.empty()) {
            InspectedModel im;
            std::string ierr;
            if (inspect_model_dir(model_dir, kv_dtype, im, ierr)) {
                if (cap.model.empty()) cap.model = im.default_name;
                cap.max_seq = (max_seq_override > 0) ? max_seq_override : im.kv.max_position_embeddings;
            }
        }
        if (cap.max_seq <= 0) cap.max_seq = (max_seq_override > 0) ? max_seq_override : 32768;
        cap.prefix_cache = !no_prefix_cache;
    } else {
        // Step 2: Spawn detached `xe-serve serve ...` with auto-sized --max-seq.
        if (model_dir.empty()) {
            std::fprintf(stderr,
                         "Error: No server running on %s:%d and no --model <dir> provided (or set XE_SERVE_MODEL).\n",
                         host.c_str(), port);
            return 1;
        }
        InspectedModel im;
        std::string ierr;
        if (!inspect_model_dir(model_dir, kv_dtype, im, ierr)) {
            std::fprintf(stderr, "Error: %s\n", ierr.c_str());
            return 1;
        }

        std::vector<GpuInfo> gpus = probe_gpus ? probe_gpus() : std::vector<GpuInfo>{};
        int chosen_tp = (tp_size > 0) ? tp_size : 1;
        uint64_t per_gpu_vram = 0;

        if (!gpus.empty()) {
            // Auto-select TP=2 for Qwen4 MoE if 1 card cannot hold weights + headroom and >=2 cards exist.
            constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
            if (tp_size <= 0 && im.kv.model_type == "qwen4_moe" && gpus.size() >= 2 &&
                device_idx < (int)gpus.size() &&
                gpus[(size_t)device_idx].vram_bytes > 0 &&
                gpus[(size_t)device_idx].vram_bytes < im.total_weights_bytes + 2ULL * kGiB) {
                chosen_tp = 2;
            }
            if (chosen_tp > 1) {
                uint64_t min_v = UINT64_MAX;
                int cnt = std::min(chosen_tp, (int)gpus.size());
                for (int r = 0; r < cnt; ++r) {
                    if (gpus[(size_t)r].vram_bytes > 0) min_v = std::min(min_v, gpus[(size_t)r].vram_bytes);
                }
                if (min_v != UINT64_MAX) per_gpu_vram = min_v;
            } else if (device_idx >= 0 && device_idx < (int)gpus.size()) {
                per_gpu_vram = gpus[(size_t)device_idx].vram_bytes;
            }
        }

        int chosen_max_seq = max_seq_override;
        if (chosen_max_seq <= 0) {
            if (per_gpu_vram > 0 && im.total_weights_bytes > 0) {
                bool vision_enabled = false;
                if (!no_vision) {
                    if (!vision_path.empty()) {
                        vision_enabled = true;
                    } else if (fs::is_regular_file(fs::path(model_dir) / "qwen4_vision.safetensors")) {
                        vision_enabled = true;
                    } else {
                        std::ifstream idx_in(fs::path(model_dir) / "model.safetensors.index.json");
                        if (idx_in) {
                            std::string idx_txt((std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
                            if (idx_txt.find("\"model.visual.patch_embed.proj.weight\"") != std::string::npos) {
                                vision_enabled = true;
                            }
                        }
                    }
                }
                ContextSizingInput csi;
                csi.per_gpu_vram_bytes = per_gpu_vram;
                csi.tp_size = chosen_tp;
                csi.max_concurrent = max_concurrent;
                csi.total_weights_bytes = im.total_weights_bytes;
                const int eff_loop_depth = want_loop ? (loop_depth > 0 ? loop_depth : 3) : 1;
                if (want_loop && eff_loop_depth > 1 && max_concurrent > 1) {
                    std::fprintf(stderr, "Error: --loop currently requires --max-concurrent 1\n");
                    return 1;
                }
                // vram leaves the historical 1 GiB; ram needs only the transient VRAM of one encode.
                const xe2::VisionWeightResidency vision_residency = xe2::resolve_vision_residency({
                    vision_residency_flag, vision_residency_arg, std::getenv("XE_VISION_RESIDENCY"), no_vision,
                    vision_enabled, true, "qwen4"});
                if (vision_enabled) {
                    xe2::Qwen4VisionConfig vcfg;
                    xe2::vision::load_vision_config_from_dir(model_dir, vcfg);
                    csi.vision_vram_bytes = xe2::vision::vision_vram_reserve_bytes(vcfg, vision_residency);
                }
                csi.loop_depth = eff_loop_depth;
                csi.kv = im.kv;
                ContextSizingResult csr = compute_auto_max_seq(csi);
                chosen_max_seq = csr.max_seq;
                std::fprintf(stderr,
                             "[agent] Auto max-seq: %d tokens (per-GPU VRAM=%.2f GiB, weights=%.2f GiB/rank, "
                             "KV=%llu B/tok, TP=%d, slots=%d)\n",
                             chosen_max_seq,
                             (double)per_gpu_vram / 1073741824.0,
                             (double)csr.per_rank_weight_bytes / 1073741824.0,
                             (unsigned long long)csr.kv_bytes_per_token,
                             chosen_tp, max_concurrent);
            } else {
                chosen_max_seq = 32768;
            }
        }

        const std::string self_exe = resolve_self_exe(argv[0]);
        std::vector<std::string> srv_args = {
            self_exe, "serve",
            "--model", model_dir,
            "--host", host,
            "--port", std::to_string(port),
            "--max-seq", std::to_string(chosen_max_seq),
            "--kv-dtype", kv_dtype,
        };
        if (!served_model_name.empty()) { srv_args.push_back("--served-model-name"); srv_args.push_back(served_model_name); }
        if (!api_key.empty()) { srv_args.push_back("--api-key"); srv_args.push_back(api_key); }
        if (!kernels_dir.empty()) { srv_args.push_back("--kernels"); srv_args.push_back(kernels_dir); }
        if (chosen_tp > 1) { srv_args.push_back("--tp"); srv_args.push_back(std::to_string(chosen_tp)); }
        else if (device_idx > 0) { srv_args.push_back("--device"); srv_args.push_back(std::to_string(device_idx)); }
        if (!devices_csv.empty()) { srv_args.push_back("--devices"); srv_args.push_back(devices_csv); }
        if (max_concurrent > 1) { srv_args.push_back("--max-concurrent"); srv_args.push_back(std::to_string(max_concurrent)); }
        if (!keep_running) { srv_args.push_back("--idle-exit"); srv_args.push_back(idle_exit); }
        if (!reasoning_effort.empty()) { srv_args.push_back("--reasoning-effort"); srv_args.push_back(reasoning_effort); }
        else if (no_think) srv_args.push_back("--no-think");
        if (want_loop) { srv_args.push_back("--loop"); if (!loop_dir.empty()) srv_args.push_back(loop_dir); }
        if (loop_depth > 0) { srv_args.push_back("--loop-depth"); srv_args.push_back(std::to_string(loop_depth)); }
        if (no_vision) { srv_args.push_back("--no-vision"); }
        else if (!vision_path.empty()) { srv_args.push_back("--vision"); srv_args.push_back(vision_path); }
        if (vision_residency_flag) { srv_args.push_back("--vision-residency"); srv_args.push_back(vision_residency_arg); }
        if (no_prefix_cache) srv_args.push_back("--no-prefix-cache");
        if (prefix_cache_mb >= 0) { srv_args.push_back("--prefix-cache-mb"); srv_args.push_back(std::to_string(prefix_cache_mb)); }
        if (want_dflash) { srv_args.push_back("--dflash"); if (!dflash_dir.empty()) srv_args.push_back(dflash_dir); }
        if (dflash_k > 0) { srv_args.push_back("--dflash-k"); srv_args.push_back(std::to_string(dflash_k)); }
        if (!dflash_vocab_map.empty()) { srv_args.push_back("--dflash-vocab-map"); srv_args.push_back(dflash_vocab_map); }
        if (!dflash2_dir.empty()) { srv_args.push_back("--dflash2"); srv_args.push_back(dflash2_dir); }
        if (!ngram_table.empty()) { srv_args.push_back("--ngram-table"); srv_args.push_back(ngram_table); }
        if (mtp_k > 0) { srv_args.push_back("--mtp-k"); srv_args.push_back(std::to_string(mtp_k)); }

        if (dry_run) {
            cap.model = served_model_name.empty() ? im.default_name : served_model_name;
            cap.max_seq = chosen_max_seq;
            cap.prefix_cache = (!no_prefix_cache && im.kv.model_type == "qwen4_moe");
            std::printf("# Would spawn detached server:\n#  ");
            for (const auto& s : srv_args) std::printf(" %s", s.c_str());
            std::printf("\n");
        } else {
            const std::string rdir = runtime_dir();
            xep::make_dirs_private(rdir);
            const std::string pfile = pidfile_path(port);
            const std::string lfile = logfile_path(port);

            if (!api_key.empty()) xep::set_env("XE_SERVE_API_KEY", api_key.c_str());
            pid_t child = xep::spawn_detached(srv_args, lfile);
            if (child < 0) {
                std::fprintf(stderr, "Error: failed to start detached xe-serve (log: %s)\n", lfile.c_str());
                return 1;
            }

            {
                std::string tmp = pfile + ".tmp";
                std::ofstream ofs(tmp, std::ios::trunc);
                ofs << (long long)child << "\n";
                ofs.close();
                xep::replace_file(tmp, pfile);
            }

            std::fprintf(stderr, "[agent] Started detached xe-serve (pid=%lld, port=%d, max_seq=%d, log=%s)\n",
                         (long long)child, port, chosen_max_seq, lfile.c_str());
            std::fprintf(stderr, "[agent] Waiting for model to finish loading...\n");

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
            while (std::chrono::steady_clock::now() < deadline) {
                if (!xep::process_alive(child)) {
                    std::fprintf(stderr, "Error: Spawned xe-serve exited early. Check log: %s\n", lfile.c_str());
                    std::error_code rec;
                    fs::remove(pfile, rec);
                    return 1;
                }
                int hs = 0;
                std::string hb;
                if (http_get_local(host, port, "/health", "", hs, hb, 1000) && hs == 200) {
                    int cs = 0;
                    std::string cb;
                    if (http_get_local(host, port, "/v1/capabilities", api_key, cs, cb, 2000) && cs == 200) {
                        std::string perr;
                        if (parse_capabilities(cb, cap, perr)) {
                            std::string cerr;
                            if (!check_protocol_compatibility(cap, hinfo->name, cerr)) {
                                std::fprintf(stderr, "Error: %s\n", cerr.c_str());
                                return 1;
                            }
                            have_cap = true;
                            break;
                        }
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (!have_cap) {
                std::fprintf(stderr, "Error: Timed out waiting for xe-serve on %s:%d. Check log: %s\n",
                             host.c_str(), port, lfile.c_str());
                return 1;
            }
        }
    }

    // Step 3: Build launch plan.
    LaunchConfig lcfg;
    lcfg.harness = hinfo->name;
    lcfg.host = host;
    lcfg.port = port;
    lcfg.model_id = !cap.model.empty() ? cap.model : served_model_name;
    lcfg.max_seq = (cap.max_seq > 0) ? cap.max_seq : ((max_seq_override > 0) ? max_seq_override : 32768);
    lcfg.api_key = api_key;
    lcfg.prefix_cache = cap.prefix_cache;
    lcfg.sync_config = sync_config;
    lcfg.reasoning_effort = reasoning_effort;
    if (const char* np = std::getenv("NO_PROXY")) lcfg.existing_no_proxy = np;
    lcfg.extra_args = extra_args;

    LaunchPlan plan;
    std::string perr;
    if (!build_launch_plan(lcfg, plan, perr, env_only_mode)) {
        std::fprintf(stderr, "Error: %s\n", perr.c_str());
        return 1;
    }

    if (env_only_mode) {
        std::string exports = format_env_exports(plan);
        std::fwrite(exports.data(), 1, exports.size(), stdout);
        return 0;
    }

    if (plan.print_only) {
        std::fwrite(plan.instructions.data(), 1, plan.instructions.size(), stdout);
        return 0;
    }

    if (sync_config && !dry_run) {
        std::string written, serr;
        const std::string base_v1 = "http://" + host + ":" + std::to_string(port) + "/v1";
        if (!sync_agent_models_json(plan.harness, base_v1, api_key, lcfg.model_id, lcfg.max_seq, written, serr)) {
            std::fprintf(stderr, "Error: %s\n", serr.c_str());
            return 1;
        }
        std::fprintf(stderr, "[agent] Synced provider 'xe-serve' to %s\n", written.c_str());
    }

    if (dry_run) {
        std::string exports = format_env_exports(plan);
        std::fwrite(exports.data(), 1, exports.size(), stdout);
        std::printf("%s", xep::kExecPrefix);
        for (const auto& a : plan.argv) std::printf(" %s", xep::shell_quote(a).c_str());
        std::printf("\n");
        return 0;
    }

    // Apply env mutations and run the harness. On Windows the process image cannot be replaced, so
    // the harness always runs as a child and its exit code is propagated.
    for (const auto& u : plan.unset_env) xep::unset_env(u.c_str());
    for (const auto& kv : plan.set_env) xep::set_env(kv.first.c_str(), kv.second.c_str());

    const int rc = xep::exec_wait(plan.argv, /*inherit_io=*/true);
    if (rc == 127) {
        std::fprintf(stderr, "Error: Failed to start '%s' (is it installed and in PATH?)\n",
                     plan.argv.empty() ? "" : plan.argv[0].c_str());
    }
    return rc;
}

inline int run_agent_subcommand(int argc, char** argv, ProbeGpusFn probe_gpus) {
    return run_agent_or_env_subcommand(argc, argv, /*env_only_mode=*/false, std::move(probe_gpus));
}

inline int run_env_subcommand(int argc, char** argv, ProbeGpusFn probe_gpus) {
    return run_agent_or_env_subcommand(argc, argv, /*env_only_mode=*/true, std::move(probe_gpus));
}

} // namespace xe2::agent
