// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "addons.hpp"
#include "agent_launcher.hpp"
#include "drafter.hpp"
#include "eos_ids.hpp"
#include "gemma4_dflash.hpp"
#include "gemma4_mtp.hpp"
#include "gemma4_model.hpp"
#include "http_server.hpp"
#include "structured_speculative.hpp"
#include "thinking_budget.hpp"
#include "proto_common.hpp"
#include "update_check.hpp"
#include "version.hpp"
#include "vram_reserve.hpp"
#include "inkling2_dspark.hpp"
#include "inkling2_model.hpp"
#include "json_mini.hpp"
#include "llama_model.hpp"
#include "mem_summary.hpp"
#include "quickstart_advisor.hpp"
#include "nemotron_h_cli.hpp"
#include "nemotron_h_dflash.hpp"
#include "nemotron_h_model.hpp"
#include "qwen3_hybrid_model.hpp"
#include "qwen3_dflash2.hpp"
#include "qwen4_model.hpp"
#include "qwen4_vision.hpp"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_suffix_cascade.hpp"
#include "sampler.hpp"
#include "checkpoint_inspect.hpp"
#include "cli_config.hpp"
#include "env_num.hpp"
#include "cli_repl.hpp"
#include "qwen4_moe_kv_lend.hpp"
#include "qwen4_nvme_prefix_cache.hpp"
#include "qwen4_prefill_checkpoint.hpp"
#include "qwen4_interleave_policy.hpp"
#include "qwen4_layer_slice.hpp"
#include "qwen4_swarm_scheduler.hpp"
#include "qwen4_tp_int8.hpp"
#include "qwen4_tp_ratio.hpp"
#include "qwen4_verify_rows.hpp"
#include <cmath>
#include <optional>
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <limits>
#include <thread>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include "platform.hpp"
#include <vector>

namespace fs = std::filesystem;

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            size_t idx = 0;
            int v = std::stoi(item, &idx);
            if (idx != item.size()) throw std::runtime_error("Invalid token id in CSV: " + item);
            out.push_back(v);
        }
    }
    return out;
}

// Comma-separated integers for topology flags (--devices, --pp-split). Every token must be a complete integer:
// `0x`, `1y` and `1.9` are rejected instead of being read as 0, 1 and 1.
static std::vector<int> parse_csv_ints_named(const std::string& csv, const char* what) {
    std::vector<int> out;
    size_t p = 0;
    while (p < csv.size()) {
        const size_t c = csv.find(',', p);
        const std::string tok = (c == std::string::npos) ? csv.substr(p) : csv.substr(p, c - p);
        size_t idx = 0;
        int v = 0;
        try { v = std::stoi(tok, &idx); } catch (...) { idx = 0; }
        if (idx == 0 || idx != tok.size()) {
            throw std::runtime_error(std::string(what) + " expects comma-separated integers (got '" + csv + "')");
        }
        out.push_back(v);
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

static std::string resolve_kernel_dir(const std::string& requested, bool explicit_flag) {
    if (explicit_flag) {
        if (!fs::is_directory(requested)) {
            throw std::runtime_error("Explicit --kernels directory does not exist: " + requested);
        }
        return requested;
    }
    if (fs::is_directory("kernels")) return "kernels";
    const std::string exe_path = xep::self_exe_path();
    if (!exe_path.empty()) {
        fs::path exe_dir = fs::path(exe_path).parent_path();
        fs::path c1 = exe_dir / "kernels";
        if (fs::is_directory(c1)) return c1.string();
        fs::path c2 = exe_dir.parent_path() / "kernels";
        if (fs::is_directory(c2)) return c2.string();
    }
    throw std::runtime_error("Cannot find kernels/ directory (pass --kernels <dir>)");
}

static std::string default_model_name(const std::string& model_dir) {
    fs::path p(model_dir);
    std::string name = p.filename().string();
    if (name.empty()) name = p.parent_path().filename().string();
    return name.empty() ? "local-model" : name;
}

static std::string detect_model_type(const std::string& model_dir) {
    if (model_dir.size() >= 5) {
        std::string ext = model_dir.substr(model_dir.size() - 5);
        for (char& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        if (ext == ".gguf") {
        throw std::runtime_error(
            "GGUF files are not supported by xe-serve (fail-closed DNR-014). "
            "xe-serve runs native XeBit (XeBit4 / XeBit3.6m / XeBit3) checkpoints for Qwen3.5/3.8, Gemma-4-26B-A4B, and Llama/Nanbeige, "
            "plus native NVFP4/MXFP8 Inkling-2-Mini. For GGUF models, use llama.cpp (SYCL/Vulkan).");
        }
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("Model path is not a directory: " + model_dir +
                                 " (pass a HuggingFace-style XeBit or Inkling-2 checkpoint directory containing config.json)");
    }
    std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        throw std::runtime_error("Cannot open " + cfg_path +
                                 " (xe-serve expects a native XeBit or Inkling-2 checkpoint directory; GGUF/AWQ/EXL2/raw BF16 are not supported)");
    }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt);
    if (!j.has("model_type") || j.at("model_type").type != JsonVal::String) {
        throw std::runtime_error("Missing string model_type in " + cfg_path);
    }
    return canonical_model_family(j.at("model_type").as_str());
}

static xe2::Gemma4Config read_gemma4_config(const std::string& model_dir) {
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Cannot open " + cfg_path);
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    return xe2::parse_gemma4_text_config(root.has("text_config") ? root.at("text_config") : root);
}

// Physical VRAM one Qwen4 serving slot maps at full max_seq under unified paged KV (byte model: q4_kv_slot_bytes).
static uint64_t qwen4_paged_kv_slot_bytes(const std::string& model_dir, int max_seq, xe2::Q4KvLayout kv_layout, bool with_mtp) {
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Cannot open " + cfg_path);
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    std::vector<bool> is_linear;
    for (const auto& lt : tc.at("layer_types").arr) is_linear.push_back(lt.as_str() == "linear_attention");
    const xe2::Q4KvGeometry geom = xe2::q4_kv_geometry(
        is_linear, (uint32_t)tc.at("num_key_value_heads").as_int(), (uint32_t)tc.at("head_dim").as_int(),
        tc.has("indexer_head_dim") ? (uint32_t)tc.at("indexer_head_dim").as_int() : 128u,
        tc.has("indexer_compress_ratio") ? (uint32_t)tc.at("indexer_compress_ratio").as_int() : 4u, with_mtp);
    return xe2::q4_kv_slot_bytes(geom, kv_layout, (uint64_t)max_seq).total();
}

static xe2::SamplingParams load_model_card_sampling(const std::string& model_dir) {
    xe2::SamplingParams sp;
    std::string path = model_dir + "/generation_config.json";
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "[sampling] Notice: no generation_config.json found; defaulting to greedy unless --temp is set.\n"); return sp; }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt); // Fail-closed on malformed JSON
    bool do_sample = j.has("do_sample") ? j.at("do_sample").as_bool() : false; // HF default
    if (do_sample) {
        sp.temperature = j.has("temperature") ? (float)j.at("temperature").as_double() : 1.0f;
        sp.top_p = j.has("top_p") ? (float)j.at("top_p").as_double() : 1.0f;
        sp.top_k = j.has("top_k") ? (int)j.at("top_k").as_int() : 0;
    } else {
        sp.temperature = 0.0f;
    }
    return sp;
}

struct SessionIO {
    TokenCallback on_token = nullptr;
    GenerateStats* stats = nullptr;
    bool quiet = false;
    bool print_tokens = true;
    // Polled between prefill chunks: true = client gone / server stopping. Without it a dropped
    // client's whole prefill would still run before the first token callback could notice.
    std::function<bool()> abort_probe = nullptr;
    xe2::StructuredOutput* structured = nullptr;
    // This session's copy of the request's budget; null = no budget. Shared so a copied SessionIO counts once.
    std::shared_ptr<xe2::ThinkingBudget> thinking_budget;
    std::function<void()> on_generated_token;

    bool should_abort() const { return abort_probe && abort_probe(); }
    // Drafted tokens skip the budget, so serial-only sessions draft only once the budget is settled.
    bool budget_blocks_drafts() const { return thinking_budget && !thinking_budget->settled(); }
};

static SessionIO make_server_io(const GenerateRequest& req, TokenCallback cb, GenerateStats& stats) {
    SessionIO io;
    io.on_token = std::move(cb);
    io.stats = &stats;
    io.quiet = true;
    io.print_tokens = false;
    io.abort_probe = req.abort_probe;
    io.structured = req.structured.get();
    io.on_generated_token = req.on_generated_token;
    if (req.thinking_budget.enabled()) io.thinking_budget = std::make_shared<xe2::ThinkingBudget>(req.thinking_budget);
    return io;
}

// One serial step under the thinking budget: once it is spent, the block's close token replaces the step's token
// and nothing is sampled; otherwise pick() selects the token and the budget counts it.
template <class PickFn>
static int budgeted_token(const SessionIO& io, PickFn&& pick) {
    if (!io.thinking_budget) return pick();
    bool forced = false;
    const int tok = io.thinking_budget->step(pick, forced);
    if (forced && io.structured) io.structured->accept(tok);
    return tok;
}

// Sessions without budget handling in their speculative verify must never receive a budget.
static void require_no_thinking_budget(const SessionIO& io, const char* session) {
    if (io.thinking_budget)
        throw std::logic_error(std::string(session) + " does not apply a thinking budget; budgeted requests must take the serial session");
}

static void emit_token_if_cb(const SessionIO& io, int tid, bool& hit_eos, bool is_eos_tok, bool stop_on_eos,
                            const xe2::TokenLogprobInfo* logprobs = nullptr) {
    if (io.on_generated_token) io.on_generated_token();
    if (stop_on_eos && is_eos_tok) {
        hit_eos = true;
        return;
    }
    if (io.on_token) {
        if (!io.on_token(tid, logprobs)) hit_eos = true;
    }
}

static void fill_stats(const SessionIO& io, int n_prompt, int n_gen,
                       double prefill_ms, double dec_ms, bool hit_eos,
                       int drafted, int accepted, int cached_tokens = 0,
                       int spec_rounds = 0) {
    if (!io.stats) return;
    io.stats->prompt_tokens = n_prompt;
    io.stats->cached_tokens = cached_tokens;
    io.stats->prefill_tokens = n_prompt - cached_tokens;
    io.stats->completion_tokens = n_gen;
    io.stats->prefill_ms = prefill_ms;
    io.stats->decode_ms = dec_ms;
    io.stats->finish_reason = hit_eos ? "stop" : "length";
    io.stats->spec_drafted = drafted;
    io.stats->spec_accepted = accepted;
    io.stats->spec_rounds = spec_rounds;
}

// Top of every prefill loop: a client that left (or a server that is stopping) must not keep the
// engine for the rest of a dead prefill. Returns true when the session should end here.
static bool prefill_aborted(const SessionIO& io, int pos, int n_prompt,
                            std::chrono::steady_clock::time_point t_pre0, int cached_tokens = 0) {
    if (!io.should_abort()) return false;
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    fill_stats(io, n_prompt, 0, prefill_ms, 0.0, true, 0, 0, cached_tokens);
    if (io.stats) io.stats->prefill_tokens = pos - cached_tokens;
    if (!io.quiet) std::printf("[prefill] aborted after %d/%d tokens (client gone)\n", pos, n_prompt);
    return true;
}

// Zero-copy Tier-1 live-slot prefix state for single-slot engines (Gemma-4 & Qwen3 Hybrid).
// Strict extension invariant: only reused when `tokens` is a strict prefix of the incoming prompt
// (tokens.size() < prompt.size() and equal on [0..tokens.size())), so both full-attention KV and
// sliding-window / GDN recurrent state are 100% bit-exact at position `tokens.size()`.
struct SimpleLivePrefixState {
    std::vector<int> tokens;
    bool has_dflash = false;
    bool has_mtp = false;
    // Exclusive end of the furthest KV write, including rejected proposals and pre-rewind writes.
    int kv_written = 0;

    void note_kv_write(int end) { kv_written = std::max(kv_written, end); }

    int match_strict(const std::vector<int>& prompt, bool need_dflash, int& miss_pos, std::string& miss_reason,
                     bool need_mtp = false) const {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        if (has_mtp != need_mtp) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_mtp";
            return 0;
        }
        const size_t n_live = tokens.size();
        const size_t lim = std::min(n_live, prompt.size());
        size_t common = 0;
        while (common < lim && tokens[common] == prompt[common]) ++common;
        if (common == n_live && n_live < prompt.size()) {
            miss_pos = -1;
            miss_reason.clear();
            return (int)n_live;
        }
        miss_pos = (int)common;
        miss_reason = "token_mismatch";
        return 0;
    }

    // Rewind-capable match for pure-KV engines (Gemma-4): safe whenever every sliding-window ring slot
    // in [common - window .. common - 1] is still intact (either live_len <= ring_cap_min or live_len - common <= max_rewind).
    int match_rewind(const std::vector<int>& prompt, bool need_dflash, int max_rewind, int ring_cap_min,
                     int& miss_pos, std::string& miss_reason) const {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        const int n_live = (int)tokens.size();
        const int lim = std::min(n_live, std::max(0, (int)prompt.size() - 1));
        int common = 0;
        while (common < lim && tokens[(size_t)common] == prompt[(size_t)common]) ++common;
        const int written = std::max(n_live, kv_written);
        if (common > 0 && (written <= ring_cap_min || (written - common) <= max_rewind)) {
            miss_pos = -1;
            miss_reason.clear();
            return common;
        }
        miss_pos = common;
        miss_reason = "token_mismatch";
        return 0;
    }

    void clear() {
        tokens.clear();
        has_dflash = false;
        has_mtp = false;
        kv_written = 0;
    }
};

static int run_gemma4_session(xe2::Gemma4Engine& engine,
                              const std::vector<int>& prompt,
                              int prefill_chunk,
                              int max_tokens,
                              int suffix_k,
                              bool stop_on_eos,
                              const std::set<int>& eos_ids,
                              const xe2::SamplingParams& sp,
                              const std::string& dump_logits_path,
                              const SessionIO& io = {},
                              SimpleLivePrefixState* live = nullptr) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        const int eng_ring = xe2::gemma4_sliding_ring_cap(engine.cfg_.sliding_window, engine.max_batch_);
        const int eng_slack = std::max(0, eng_ring - engine.cfg_.sliding_window);
        cached_tokens = live->match_rewind(prompt, /*need_dflash=*/false, eng_slack, eng_ring, miss_pos, miss_reason);
        if (cached_tokens > 0) {
            live->tokens.resize((size_t)cached_tokens);
        } else {
            live->clear();
            live->has_dflash = false;
        }
    }
    // Tier-2 host prefix cache (default ON without drafters, XE_GEMMA4_PREFIX_CACHE=0 to disable):
    // restore a cached prefix longer than Tier-1 holds.
    if (engine.t2_cache_) {
        const xe2::Gemma4T2Hit hit = engine.t2_restore(prompt, cached_tokens);
        if (hit.len > cached_tokens) {
            cached_tokens = hit.len;
            if (live) {
                live->clear();
                live->tokens.assign(prompt.begin(), prompt.begin() + hit.len);
                live->note_kv_write(hit.kv_written); // ring slots outside the restored rows bound later rewinds
            }
        }
    }
    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                              need_logits ? logits_host.data() : nullptr,
                              false);
        if (live) {
            live->note_kv_write(pos + chunk);
            live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        }
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                 : prefill_out_toks[chunk - 1];
            });
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    // Snapshot before decode overwrites ring slots (adds the D2H of the uncached rows to time-to-first-token).
    if (engine.t2_cache_) engine.t2_capture(prompt);

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && !io.budget_blocks_drafts()) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        // Structured output keeps the bits of serial decode: every verify row stays in the anchor's split-KV bucket.
        while (io.structured && k > 0 && xe2::Gemma4Engine::decode_bucket(pos + k) != xe2::Gemma4Engine::decode_bucket(pos)) --k;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false,
                                 /*m_invariant=*/io.structured != nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    tree.tokens.data() + 1, k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            if (live) {
                live->note_kv_write(pos + 1 + k);
                live->tokens.push_back(cur_tok);
                for (int i = 0; i < n_acc; ++i) live->tokens.push_back(tree.tokens[1 + i]);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (live) {
                live->note_kv_write(pos + 1);
                live->tokens.push_back(cur_tok);
            }
            next_tok = budgeted_token(io, [&] {
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    return sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                }
                if (do_sample) return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                return next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Block verification for Gemma-4 DFlash and E4B MTP. Each step drafts K tokens after the anchor and verifies
// [anchor, drafts] in one target forward (M = K + 1). The verify forward runs m_invariant (M=1 kernels per row) and
// never straddles a split-KV bucket, so each verify row equals serial decode bit for bit.
//   greedy                 : accept the longest prefix equal to the target argmax, then the target argmax (bonus).
//   DFlash sampled top-k  : exact rejection over the draft and target top-k laws.
//   sampled, other filters : greedy drafts (point-mass q), exact target sample per position (accept iff equal).
//   structured output      : greedy drafts, grammar-masked target selection (structured_speculative.hpp).
// Logprob requests run the serial session.
template<class Drafter>
static int run_gemma4_spec_session(xe2::Gemma4Engine& engine,
                                     Drafter& drafter,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const SessionIO& io = {},
                                     SimpleLivePrefixState* live = nullptr) {
    require_no_thinking_budget(io, "Gemma-4 DFlash / MTP verify");
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    constexpr bool dflash = std::is_same_v<Drafter, xe2::Gemma4DFlashDrafter>;
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool q_topk = sp.uses_gpu_topk() && !io.structured;
    const int q_top_k = q_topk ? sp.top_k : 0;
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits_host;
    if (do_sample && !q_topk) logits_host.resize((size_t)(draft_k + 1) * vocab_size);
    else if (do_sample) logits_host.resize((size_t)vocab_size);

    auto t_pre0 = std::chrono::steady_clock::now();
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        const int eng_ring = xe2::gemma4_sliding_ring_cap(engine.cfg_.sliding_window, engine.max_batch_);
        const int eng_slack = std::max(0, eng_ring - engine.cfg_.sliding_window);
        int ring = eng_ring;
        int slack = eng_slack;
        if constexpr (dflash) {
            const int df_ring = std::min(engine.max_seq_, drafter.cfg().sliding_window + 256);
            ring = std::min(ring, df_ring);
            slack = std::min(slack, std::max(0, df_ring - drafter.cfg().sliding_window));
        }
        cached_tokens = live->match_rewind(prompt, dflash, slack, ring, miss_pos, miss_reason);
        if (cached_tokens > 0) {
            live->tokens.resize((size_t)cached_tokens);
        } else {
            live->clear();
            live->has_dflash = dflash;
        }
    }
    int pos = cached_tokens;
    int first_tok = 0;
    const int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        const int chunk = std::min(prefill_chunk, n_prompt - pos);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr, is_last,
                             (is_last && do_sample) ? logits_host.data() : nullptr, false);
        if constexpr (dflash) drafter.ingest_context(pos, chunk, 0);
        else if (is_last) drafter.set_target_hidden_row(chunk > engine.max_decode_batch_ ? 0 : chunk - 1);
        if (live) {
            live->note_kv_write(pos + chunk);
            live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        }
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    xe2::host_profile_report("prefill");
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    !do_sample ? "greedy: exact argmax verify"
                                : (dflash && q_topk ? "sampled: rejection over top-k laws" : "sampled: greedy drafts, exact target sample"));
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int cur_tok = first_tok;
    int steps = 0, total_drafted = 0, total_accepted = 0;
    int spec_rounds = 0;
    double draft_ms = 0.0, verify_ms = 0.0, ingest_ms = 0.0;
    std::vector<int> drafts(8), v_toks(8), v_pos(8), next_toks(8);
    std::vector<std::vector<int>> q_ids;
    std::vector<std::vector<float>> q_probs;
    float tk_v[8 * 64];
    int tk_i[8 * 64];
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    const auto t_dec0 = now();
    const int k_max = std::min(draft_k, drafter.max_draft());
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int remaining = max_tokens - (int)gen.size();
        int k = std::min(k_max, remaining - 1);
        k = std::min(k, engine.max_seq_ - pos - 2);
        // Every verify row must share the split-KV bucket of serial decode at its own position (bit-exact rows).
        while (k > 0 && xe2::Gemma4Engine::decode_bucket(pos + k) != xe2::Gemma4Engine::decode_bucket(pos)) --k;
        int n_acc = 0;
        int bonus = 0;
        if (k <= 0) {
            auto tv = now();
            engine.forward_batch(&cur_tok, &pos, 1, &next_toks[0], true, (do_sample && !q_topk) ? logits_host.data() : nullptr, false);
            if (q_topk) {
                engine.read_topk_logits(1, q_top_k, tk_v, tk_i);
                bonus = sampler.sample_from_topk(tk_v, tk_i, q_top_k, sp);
            } else if (do_sample) {
                bonus = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            } else {
                bonus = next_toks[0];
            }
            verify_ms += ms_since(tv);
        } else {
            auto td = now();
            if constexpr (dflash) drafter.propose(cur_tok, pos, k, drafts.data(), &sp, &sampler, q_top_k, &q_ids, &q_probs);
            else drafter.propose(cur_tok, pos, k, drafts.data());
            draft_ms += ms_since(td);
            auto tv = now();
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = drafts[i];
                v_pos[1 + i] = pos + 1 + i;
            }
            // Default m_invariant=true guarantees bit-exact greedy parity (ndiff=0) vs serial M=1 decode.
            // Opt-in XE_G4DF_BATCH_VERIFY=1 enables faster batched W4A8 verify (non-bit-exact).
            static const bool g4df_batch_verify = (std::getenv("XE_G4DF_BATCH_VERIFY") != nullptr &&
                                                   std::string(std::getenv("XE_G4DF_BATCH_VERIFY")) == "1");
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false,
                                 /*m_invariant=*/!dflash || !g4df_batch_verify);
            if (dflash && g4df_batch_verify && io.stats) io.stats->inexact_reason = "g4df_batch_verify";
            bool rejected = false;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    drafts.data(), k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                while (n_acc < k && next_toks[n_acc] == drafts[n_acc]) ++n_acc;
                bonus = next_toks[n_acc];
            } else if (q_topk) {
                engine.read_topk_logits(1 + k, q_top_k, tk_v, tk_i);
                for (int i = 0; i < k && !rejected; ++i) {
                    int repl = 0;
                    const float* values = tk_v + (size_t)i * q_top_k;
                    const int* ids = tk_i + (size_t)i * q_top_k;
                    bool accepted;
                    if constexpr (dflash) {
                        accepted = sampler.verify_draft_token_dist_topk(values, ids, q_top_k, drafts[i],
                                                                       q_ids[i].data(), q_probs[i].data(),
                                                                       (int)q_ids[i].size(), sp, repl);
                    } else {
                        accepted = sampler.verify_draft_token_topk(values, ids, q_top_k, drafts[i], sp, repl);
                    }
                    if (accepted) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                    }
                }
                if (!rejected) bonus = sampler.sample_from_topk(tk_v + (size_t)k * q_top_k, tk_i + (size_t)k * q_top_k, q_top_k, sp);
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                for (int i = 0; i < k && !rejected; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token(logits_host.data() + (size_t)i * vocab_size, vocab_size, drafts[i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                    }
                }
                if (!rejected) bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            verify_ms += ms_since(tv);
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            if constexpr (!dflash) {
                if (stop_on_eos) {
                    const auto end = drafts.begin() + n_acc;
                    const auto eos = std::find_if(drafts.begin(), end, is_eos);
                    if (eos != end) n_acc = (int)(eos - drafts.begin()) + 1;
                }
            }
            total_accepted += n_acc;
        }
        steps += 1;
        // Commit: anchor (already emitted) + accepted drafts, then the bonus token becomes the next anchor.
        auto ti = now();
        if constexpr (dflash) drafter.ingest_context(pos, 1 + n_acc, 0);
        else drafter.set_target_hidden_row(n_acc);
        ingest_ms += ms_since(ti);
        if (live) {
            live->note_kv_write(pos + 1 + std::max(k, 0));
            live->tokens.push_back(cur_tok);
            for (int i = 0; i < n_acc; ++i) live->tokens.push_back(drafts[i]);
        }
        for (int i = 0; i < n_acc && !hit_eos && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(drafts[i]);
            emit_token_if_cb(io, drafts[i], hit_eos, is_eos(drafts[i]), stop_on_eos);
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    xe2::host_profile_report("decode");
    const double dec_ms = ms_since(t_dec0);
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s", gen_after_first, steps, dec_ms, tok_s);
        std::printf(" [%s-g4-K%d: drafted=%d accepted=%d accept_rate=%.1f%% tau=%.2f tok/step | draft=%.2fms verify=%.2fms ingest=%.2fms per step]\n",
                    dflash ? "dflash" : "mtp", k_max, total_drafted, total_accepted, total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                    (double)gen_after_first / std::max(1, steps),
                    draft_ms / std::max(1, steps), verify_ms / std::max(1, steps), ingest_ms / std::max(1, steps));
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Serial greedy/sampled session for the dense Llama engine and the NemotronH engine (same forward_batch contract).
// The sessions pick the GPU top-p path with `if constexpr (requires ...)`: keep these engines on it.
static_assert(requires(xe2::NemotronHEngine& e, xe2::GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); });
static_assert(requires(xe2::Qwen4Engine& e, xe2::GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); });

template <class SerialEngine>
static int run_llama_session(SerialEngine& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int suffix_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {}) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                 : prefill_out_toks[chunk - 1];
            });
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int nucleus_fallbacks = 0;  // GPU top-64 steps whose top-p nucleus needed the full logits
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && !io.budget_blocks_drafts()) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            bool gpu_nucleus = false;  // top-p from the GPU top-64 + softmax mass (engines that provide it)
            if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                gpu_nucleus = !io.structured && xe2::Sampler::nucleus_from_topk_ok(sp);
            }
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk && !gpu_nucleus) ? logits_host.data() : nullptr);
            next_tok = budgeted_token(io, [&] {
                int picked = next_tok;
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    return sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                }
                if (gpu_nucleus) {
                    if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                        xe2::GpuTop64Mass g;
                        engine.read_top64_and_mass(sp.temperature, g);
                        if (!sampler.sample_nucleus_from_topk(g, vocab_size, sp, picked)) {
                            engine.read_all_logits(logits_host.data(), 1);
                            picked = sampler.sample_one(logits_host.data(), vocab_size, sp);
                            nucleus_fallbacks += 1;
                        }
                        return picked;
                    }
                }
                if (do_sample) return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                return picked;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d steps]", nucleus_fallbacks);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// NemotronH + DFlash block drafter (src/nemotron_h_dflash.hpp). One round: greedy drafts, one target verify of the
// anchor + K drafts (NemotronHEngine::verify_rows), then the Mamba state advances over the committed rows only
// (commit_verify) and those rows enter the drafter's context. Each emitted token is the target's own choice at its
// row, made by the call serial decode makes there (argmax, GPU top-k, top-p from the GPU top-64, or the full row),
// and the draft is accepted only when it equals that choice: greedy output equals serial greedy, and sampled output
// equals serial sampled output for the same seed (one sampler draw per emitted token in both).
static int run_nemotron_h_dflash_session(xe2::NemotronHEngine& engine,
                                         xe2::NemotronHDFlashDrafter& drafter,
                                         const std::vector<int>& prompt,
                                         int prefill_chunk,
                                         int max_tokens,
                                         int draft_k,
                                         bool stop_on_eos,
                                         const std::set<int>& eos_ids,
                                         const xe2::SamplingParams& sp,
                                         const SessionIO& io = {}) {
    require_no_thinking_budget(io, "NemotronH DFlash verify");
    if (io.structured || sp.reports_logprobs()) throw std::logic_error("nemotron_h dflash: structured output and logprobs run serial");
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    const bool gpu_tk = sp.uses_gpu_topk();
    const bool gpu_nucleus = !gpu_tk && xe2::Sampler::nucleus_from_topk_ok(sp);
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits_host(do_sample ? (size_t)vocab_size : 0);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    // Prompt: chunks of prefill_chunk <= kMaxChunk rows (the tap buffer holds one chunk), each ingested into the context.
    const auto t_pre0 = now();
    const int n_prompt = (int)prompt.size();
    int pos = 0;
    int first_tok = 0;
    std::vector<int> positions_buf(xe2::NemotronHEngine::kMaxChunk), prefill_out(xe2::NemotronHEngine::kMaxChunk);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        const int chunk = std::min(prefill_chunk, n_prompt - pos);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[(size_t)i] = pos + i;
        engine.forward_batch(&prompt[(size_t)pos], positions_buf.data(), chunk, is_last ? prefill_out.data() : nullptr, is_last,
                             (is_last && do_sample) ? logits_host.data() : nullptr);
        drafter.ingest_context(pos, chunk, 0);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, nullptr, eos_ids)
                                  : prefill_out[(size_t)chunk - 1];
        }
        pos += chunk;
    }
    const double prefill_ms = ms_since(t_pre0);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n", sp.temperature, sp.top_p, sp.top_k,
                    (unsigned long long)sp.seed, do_sample ? "sampled: greedy drafts, the target samples each row" : "greedy: exact argmax verify");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, prefill_ms,
                    n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    std::vector<int> gen{first_tok};
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);
    // The target's token at verify row r, chosen exactly as serial decode chooses it at that position.
    int nucleus_fallbacks = 0;
    auto target_choice = [&](int r, const int* greedy_rows) -> int {
        if (!do_sample) return greedy_rows[r];
        if (gpu_tk) {
            float v[64];
            int ids[64];
            engine.read_verify_topk(r, sp.top_k, v, ids);
            return sampler.sample_from_topk(v, ids, sp.top_k, sp);
        }
        if (gpu_nucleus) {
            xe2::GpuTop64Mass g;
            int tok = 0;
            engine.read_verify_top64_and_mass(r, sp.temperature, g);
            if (sampler.sample_nucleus_from_topk(g, vocab_size, sp, tok)) return tok;
            nucleus_fallbacks += 1;
            engine.read_verify_logits(r, logits_host.data());
            return sampler.sample_one(logits_host.data(), vocab_size, sp);
        }
        engine.read_verify_logits(r, logits_host.data());
        return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, nullptr, eos_ids);
    };

    int cur_tok = first_tok;
    int rounds = 0, total_drafted = 0, total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    const int k_max = std::min(draft_k, drafter.max_draft());
    std::vector<int> drafts((size_t)k_max + 1), v_toks((size_t)k_max + 1), next_toks((size_t)k_max + 1);
    std::vector<int> accept_hist((size_t)k_max + 1, 0);
    const auto t_dec0 = now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int k = xe2::nemotron_h_dflash_round_k(k_max, max_tokens, (int)gen.size(), engine.max_seq_, pos);
        if (k > 0) {
            const auto td = now();
            drafter.propose(cur_tok, pos, k, drafts.data());
            draft_ms += ms_since(td);
        }
        const auto tv = now();
        v_toks[0] = cur_tok;
        for (int i = 0; i < k; ++i) v_toks[(size_t)i + 1] = drafts[(size_t)i];
        engine.verify_rows(v_toks.data(), pos, 1 + k, next_toks.data());
        int n_acc = 0;
        int bonus = target_choice(0, next_toks.data());
        while (n_acc < k && bonus == drafts[(size_t)n_acc]) {
            ++n_acc;
            bonus = target_choice(n_acc, next_toks.data());
        }
        verify_ms += ms_since(tv);
        const auto tc = now();
        engine.commit_verify(1 + n_acc);
        drafter.ingest_context(pos, 1 + n_acc, 0);
        commit_ms += ms_since(tc);
        rounds += 1;
        if (k > 0) {
            total_drafted += k;
            total_accepted += n_acc;
            accept_hist[(size_t)n_acc] += 1;
        }
        for (int i = 0; i < n_acc && !hit_eos && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(drafts[(size_t)i]);
            emit_token_if_cb(io, drafts[(size_t)i], hit_eos, is_eos(drafts[(size_t)i]), stop_on_eos);
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    const double dec_ms = ms_since(t_dec0);
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s", gen_after_first, rounds, dec_ms, tok_s);
        std::printf(" [dflash-nh-K%d: drafted=%d accepted=%d accept_rate=%.1f%% tau=%.2f tok/round | draft=%.2fms "
                    "verify=%.2fms commit=%.2fms per round]",
                    k_max, total_drafted, total_accepted, total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                    (double)gen_after_first / std::max(1, rounds), draft_ms / std::max(1, rounds),
                    verify_ms / std::max(1, rounds), commit_ms / std::max(1, rounds));
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d rows]", nucleus_fallbacks);
        std::printf("\n[dflash-nh] accepted drafts per round:");
        for (size_t a = 0; a < accept_hist.size(); ++a) std::printf(" %zu:%d", a, accept_hist[a]);
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_qwen3_hybrid_session(xe2::Qwen3HybridEngine& engine,
                                    const std::vector<int>& prompt,
                                    int prefill_chunk,
                                    int max_tokens,
                                    int suffix_k,
                                    bool stop_on_eos,
                                    const std::set<int>& eos_ids,
                                    const xe2::SamplingParams& sp,
                                    const std::string& dump_logits_path,
                                    const SessionIO& io = {},
                                    SimpleLivePrefixState* live = nullptr,
                                    int mtp_k = 0) {
    // MTP verify does not apply the thinking budget: a budgeted request decodes serially.
    const bool use_mtp = (mtp_k > 0 && engine.cfg_.has_mtp && !io.thinking_budget &&
                          xe2::structured_spec_allowed(io.structured) && !sp.reports_logprobs());
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        cached_tokens = live->match_strict(prompt, /*need_dflash=*/false, miss_pos, miss_reason, use_mtp);
        if (cached_tokens == 0) {
            engine.reset_state();
            live->clear();
            live->has_dflash = false;
            live->has_mtp = use_mtp;
        }
    } else {
        engine.reset_state();
    }
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) suffix_k = 0;
    if (use_mtp) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    const bool use_gpu_topk = use_mtp && sp.uses_gpu_topk() && !io.structured;
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max({1, suffix_k + 1, mtp_k + 1}) * vocab_size);
    }
    std::vector<float> tk_vals(8ULL * 64);
    std::vector<int>   tk_idxs(8ULL * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    std::vector<int> mtp_tok_buf(use_mtp ? (size_t)std::max(prefill_chunk, 16) : 0);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (live) live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                if (!do_sample) return prefill_out_toks[chunk - 1];
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_vals.data(), tk_idxs.data());
                    return sampler.sample_from_topk(tk_vals.data(), tk_idxs.data(), sp.top_k, sp);
                }
                return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            });
            if (use_mtp) {
                for (int i = 0; i < chunk - 1; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
                mtp_tok_buf[chunk - 1] = first_tok;
                engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                                   /*from_target_h=*/true, nullptr, /*compute_lm_head=*/false, false);
            }
        } else if (use_mtp) {
            for (int i = 0; i < chunk; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
            engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                               /*from_target_h=*/true, nullptr, /*compute_lm_head=*/false, false);
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int mtp_reached[8] = {0}, mtp_acc_d[8] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool have_prefill_mtp_h = use_mtp;
    std::vector<int> last_accepted_toks, last_accepted_pos;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        if (use_mtp) {
            int k_want = std::min(mtp_k, std::min(remaining - 1, engine.max_seq_ - pos - 2));
            if (k_want > 0) {
                if (have_prefill_mtp_h) {
                    have_prefill_mtp_h = false;
                    int next_tok = 0;
                    engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                         (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
                    if (do_sample) {
                        if (use_gpu_topk) {
                            engine.read_topk_logits(1, sp.top_k, tk_vals.data(), tk_idxs.data());
                            next_tok = sampler.sample_from_topk(tk_vals.data(), tk_idxs.data(), sp.top_k, sp);
                        } else {
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                        }
                    }
                    if (live) live->tokens.push_back(cur_tok);
                    last_accepted_toks = {next_tok};
                    last_accepted_pos  = {pos};
                    decode_steps += 1;
                    pos += 1;
                    gen.push_back(next_tok);
                    cur_tok = next_tok;
                    emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
                    continue;
                }

                auto td0 = std::chrono::steady_clock::now();
                std::vector<int> draft_toks(k_want);
                std::vector<std::vector<int>> q_ids(k_want);
                std::vector<std::vector<float>> q_probs(k_want);
                const bool sample_draft = do_sample && !sp.has_penalties() && !io.structured;
                int d0_greedy = 0;
                engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                                   (int)last_accepted_toks.size(), /*from_target_h=*/true,
                                   &d0_greedy, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                if (!sample_draft) {
                    draft_toks[0] = d0_greedy;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, tk_vals.data(), tk_idxs.data());
                    draft_toks[0] = sampler.sample_topk_with_probs(tk_vals.data(), tk_idxs.data(), 64, sp,
                                                                   q_ids[0], q_probs[0]);
                } else {
                    engine.read_all_logits(logits_host.data(), 1);
                    draft_toks[0] = sampler.sample_one(logits_host.data(), vocab_size, sp);
                }

                for (int d = 1; d < k_want; ++d) {
                    int dp = pos + d - 1;
                    int dt = draft_toks[d - 1];
                    int dg = 0;
                    engine.mtp_forward(&dt, &dp, 1, /*from_target_h=*/false,
                                       &dg, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                    if (!sample_draft) {
                        draft_toks[d] = dg;
                    } else if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, tk_vals.data(), tk_idxs.data());
                        draft_toks[d] = sampler.sample_topk_with_probs(tk_vals.data(), tk_idxs.data(), 64, sp,
                                                                       q_ids[d], q_probs[d]);
                    } else {
                        engine.read_all_logits(logits_host.data(), 1);
                        draft_toks[d] = sampler.sample_one(logits_host.data(), vocab_size, sp);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

                auto tv0 = std::chrono::steady_clock::now();
                int M_ver = 1 + k_want;
                std::vector<int> v_toks(M_ver), v_pos(M_ver), next_toks(M_ver);
                v_toks[0] = cur_tok;
                v_pos[0] = pos;
                for (int d = 0; d < k_want; ++d) {
                    v_toks[1 + d] = draft_toks[d];
                    v_pos[1 + d] = pos + 1 + d;
                }
                engine.forward_batch(v_toks.data(), v_pos.data(), M_ver, next_toks.data(), true,
                                     (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, true);

                int n_acc = 0;
                int bonus = 0;
                if (io.structured) {
                    engine.read_all_logits(logits_host.data(), M_ver);
                    const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                        draft_toks.data(), k_want, sp, *io.structured, eos_ids);
                    n_acc = verdict.accepted;
                    bonus = verdict.bonus;
                } else if (!do_sample) {
                    for (int d = 0; d < k_want; ++d) {
                        if (next_toks[d] == draft_toks[d]) ++n_acc;
                        else break;
                    }
                    bonus = next_toks[n_acc];
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(M_ver, 64, tk_vals.data(), tk_idxs.data());
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        const float* rv = tk_vals.data() + (size_t)d * 64;
                        const int*   ri = tk_idxs.data() + (size_t)d * 64;
                        int repl = 0;
                        bool ok = sample_draft
                            ? sampler.verify_draft_token_dist_topk(rv, ri, 64, draft_toks[d],
                                                                   q_ids[d].data(), q_probs[d].data(),
                                                                   (int)q_ids[d].size(), sp, repl)
                            : sampler.verify_draft_token_topk(rv, ri, 64, draft_toks[d], sp, repl);
                        if (ok) {
                            ++n_acc;
                        } else {
                            bonus = repl;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus = sampler.sample_from_topk(tk_vals.data() + (size_t)k_want * 64,
                                                         tk_idxs.data() + (size_t)k_want * 64, 64, sp);
                    }
                } else {
                    engine.read_all_logits(logits_host.data(), M_ver);
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        const float* row = logits_host.data() + (size_t)d * vocab_size;
                        int repl = 0;
                        bool ok = sample_draft
                            ? sampler.verify_draft_token_dist(row, vocab_size, draft_toks[d],
                                                              q_ids[d].data(), q_probs[d].data(),
                                                              (int)q_ids[d].size(), sp, repl)
                            : sampler.verify_draft_token(row, vocab_size, draft_toks[d], sp, repl);
                        if (ok) {
                            ++n_acc;
                        } else {
                            bonus = repl;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus = sampler.sample_one(logits_host.data() + (size_t)k_want * vocab_size, vocab_size, sp);
                    }
                }
                auto tv1 = std::chrono::steady_clock::now();
                verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

                auto tc0 = std::chrono::steady_clock::now();
                engine.commit_gdn_state(pos, 1 + n_acc, /*defer=*/true);
                if (live) {
                    for (int cc = 0; cc < 1 + n_acc; ++cc) live->tokens.push_back(v_toks[cc]);
                }
                auto tc1 = std::chrono::steady_clock::now();
                commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

                decode_steps += 1;
                total_drafted += k_want;
                if (k_want > 0) spec_rounds += 1;
                total_accepted += n_acc;
                for (int d = 0; d < k_want && d < 8; ++d) {
                    if (d <= n_acc) mtp_reached[d] += 1;
                    if (d < n_acc)  mtp_acc_d[d] += 1;
                }
                last_accepted_toks.clear();
                last_accepted_pos.clear();
                for (int d = 0; d < n_acc; ++d) {
                    last_accepted_toks.push_back(draft_toks[d]);
                    last_accepted_pos.push_back(pos + d);
                }
                last_accepted_toks.push_back(bonus);
                last_accepted_pos.push_back(pos + n_acc);

                for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                    gen.push_back(draft_toks[d]);
                    emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
                    if (hit_eos) break;
                }
                if (!hit_eos && (int)gen.size() < max_tokens) {
                    gen.push_back(bonus);
                    emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
                }
                pos += 1 + n_acc;
                cur_tok = bonus;
                continue;
            } else if (live) {
                live->has_mtp = false;
            }
        }
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        k_limit = std::min(k_limit, engine.max_decode_batch_ - 1);
        xe2::DraftTree tree;
        if (k_limit > 0 && !io.budget_blocks_drafts()) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    tree.tokens.data() + 1, k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[xe2::kQ3MaxVerifyRows * 64];
                int   tk_i[xe2::kQ3MaxVerifyRows * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            engine.commit_gdn_state(pos, 1 + n_acc);

            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            if (live) {
                live->tokens.push_back(cur_tok);
                for (int i = 0; i < n_acc; ++i) live->tokens.push_back(tree.tokens[1 + i]);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (live) live->tokens.push_back(cur_tok);
            next_tok = budgeted_token(io, [&] {
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    return sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                }
                if (do_sample) return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                return next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (use_mtp) engine.drain_deferred();
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            if (use_mtp) {
                std::printf(" [mtp-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit=%.2fms | by_d:",
                            mtp_k, total_drafted, total_accepted,
                            100.0 * total_accepted / total_drafted,
                            (double)gen_after_first / std::max(1, decode_steps),
                            draft_ms / std::max(1, decode_steps),
                            verify_ms / std::max(1, decode_steps),
                            commit_ms / std::max(1, decode_steps));
                for (int d = 0; d < mtp_k && d < 8; ++d) {
                    std::printf(" d%d=%d/%d(%.0f%%)", d, mtp_acc_d[d], mtp_reached[d],
                                mtp_reached[d] > 0 ? 100.0 * mtp_acc_d[d] / mtp_reached[d] : 0.0);
                }
                std::printf("]");
            } else {
                std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                            total_drafted, total_accepted,
                            100.0 * total_accepted / total_drafted,
                            (double)gen_after_first / std::max(1, decode_steps));
            }
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}


static uint64_t graph_records(const xe2::Qwen3HybridEngine& e) {
    uint64_t n = e.l0_.records_;
    for (const auto* p : e.peers_) n += p->l0_.records_;
    return n;
}

static int run_qwen3_dflash2_session(xe2::Qwen3HybridEngine& engine,
                                     xe2::Qwen3DFlash2Drafter& dflash2,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {},
                                     SimpleLivePrefixState* live = nullptr) {
    require_no_thinking_budget(io, "Qwen3.5 DFlash-2 verify");
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        cached_tokens = live->match_strict(prompt, /*need_dflash=*/true, miss_pos, miss_reason);
        if (cached_tokens == 0) {
            engine.reset_state();
            dflash2.reset_state();
            live->clear();
            live->has_dflash = true;
        }
    } else {
        engine.reset_state();
        dflash2.reset_state();
    }
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    const xe2::SamplingParams draft_sp = xe2::structured_draft_sampling(sp, io.structured);
    const int top_k_df = dflash2.cfg_.selector_top_k;
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + draft_k) * vocab_size);
    }
    std::vector<float> tk_val((size_t)xe2::kQ3MaxVerifyRows * 64);
    std::vector<int>   tk_idx((size_t)xe2::kQ3MaxVerifyRows * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    int ingest_start = std::max(0, n_prompt - dflash2.cfg_.sliding_window);
    const bool defer_df = dflash2.defer_ctx();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));

    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        std::vector<int> out_toks(chunk, 0);
        bool need_full_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? out_toks.data() : nullptr, is_last,
                             need_full_logits ? logits_host.data() : nullptr,
                             false);
        if (cached_tokens > 0 || pos + chunk > ingest_start) {
            dflash2.ingest_context(pos, chunk, is_last && defer_df);
        }
        if (live) live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        if (is_last) {
            if (!do_sample) {
                first_tok = out_toks[chunk - 1];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                first_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
            } else {
                first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
        }
        pos += chunk;
    }
    dflash2.observe_tokens(prompt.data(), n_prompt);
    dflash2.observe_tokens(&first_tok, 1);
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    // Indexed by draft depth and by k: a block_size 9..16 drafter drafts up to 15 per round.
    int reached[xe2::kQ3MaxVerifyRows] = {0}, acc_d[xe2::kQ3MaxVerifyRows] = {0}, k_hist[xe2::kQ3MaxVerifyRows] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    const int k_max = std::min({draft_k, dflash2.max_draft(), engine.max_decode_batch_ - 1});
    const bool adaptive = dflash2.adaptive_k();
    const bool async_cmt = dflash2.async_commit();
    xe2::Qwen4AdaptiveK policy;
    xe2::Qwen4VerifyCost& cost = *dflash2.verify_cost();

    int draft_toks[xe2::kQ3MaxVerifyRows];
    int verify_toks[xe2::kQ3MaxVerifyRows];
    int verify_pos[xe2::kQ3MaxVerifyRows];
    int next_toks[xe2::kQ3MaxVerifyRows];
    float conf[xe2::kQ3MaxVerifyRows];
    std::vector<int>   q_ids((size_t)xe2::kQ3MaxVerifyRows * top_k_df);
    std::vector<float> q_probs((size_t)xe2::kQ3MaxVerifyRows * top_k_df);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_cap = std::min(k_max, std::min(dflash2.max_draft(), remaining - 1));
        k_cap = std::min(k_cap, engine.max_decode_batch_ - 1);
        if (pos + 1 + k_cap >= engine.max_seq_) {
            k_cap = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k_cap <= 0) {
            dflash2.ingest_wait();
            engine.drain_deferred();
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) {
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                    next_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
                } else {
                    next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                }
            }
            dflash2.ingest_context(pos, 1, false);
            dflash2.observe_tokens(&next_tok, 1);
            decode_steps += 1;
            if (live) {
                live->tokens.push_back(cur_tok);
                live->has_dflash = true;
            }
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        const uint64_t rec0 = adaptive ? graph_records(engine) : 0;
        auto td0 = std::chrono::steady_clock::now();
        dflash2.propose(cur_tok, pos, k_cap, draft_sp, sampler, draft_toks,
                        do_sample ? q_ids.data() : nullptr,
                        do_sample ? q_probs.data() : nullptr,
                        adaptive ? conf : nullptr);
        auto td1 = std::chrono::steady_clock::now();
        const double ms_d = std::chrono::duration<double, std::milli>(td1 - td0).count();
        draft_ms += ms_d;

        const int k = adaptive ? policy.choose(conf, k_cap, cost) : k_cap;
        const int m_ver = 1 + k;

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, m_ver, next_toks, true,
                             (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, true);

        int n_acc = 0;
        int bonus = 0;
        if (io.structured) {
            engine.read_all_logits(logits_host.data(), m_ver);
            const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                draft_toks, k, sp, *io.structured, eos_ids);
            n_acc = verdict.accepted;
            bonus = verdict.bonus;
        } else if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            bool rejected = false;
            if (use_gpu_topk) {
                engine.read_topk_logits(m_ver, sp.top_k, tk_val.data(), tk_idx.data());
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(
                            tk_val.data() + i * sp.top_k, tk_idx.data() + i * sp.top_k, sp.top_k,
                            draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(
                        tk_val.data() + k * sp.top_k, tk_idx.data() + k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), m_ver);
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist(
                            row, vocab_size, draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        auto tv_done = std::chrono::steady_clock::now();
        const double ms_v = std::chrono::duration<double, std::milli>(tv_done - tv0).count();
        verify_ms += ms_v;

        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;
        k_hist[k] += 1;
        for (int d = 0; d < k && d < xe2::kQ3MaxVerifyRows; ++d) {
            if (d <= n_acc) reached[d] += 1;
            if (d < n_acc)  acc_d[d] += 1;
        }

        int n_commit = n_acc + 1;
        auto tc0 = std::chrono::steady_clock::now();
        dflash2.observe_tokens(&bonus, 1);
        engine.commit_gdn_state(pos, n_commit, async_cmt);
        dflash2.ingest_context(pos, n_commit, async_cmt);
        auto tc1 = std::chrono::steady_clock::now();
        const double ms_c = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        commit_ms += ms_c;

        if (adaptive) {
            policy.observe(k, n_acc);
            if (graph_records(engine) == rec0) cost.observe(m_ver, ms_v, ms_d + ms_c);
        }

        if (live) {
            live->tokens.push_back(cur_tok);
            for (int i = 0; i < n_acc; ++i) live->tokens.push_back(draft_toks[i]);
        }

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += n_commit;
        cur_tok = bonus;
    }
    dflash2.ingest_wait();
    engine.drain_deferred();

    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash2-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms commit=%.2fms | by_d:",
                        k_max, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < k_max && d < xe2::kQ3MaxVerifyRows; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, acc_d[d], reached[d],
                            reached[d] > 0 ? 100.0 * acc_d[d] / reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (adaptive && total_drafted > 0) {
            int k_steps = 0;
            for (int kk = 1; kk <= k_max; ++kk) k_steps += k_hist[kk];
            std::printf("[dflash-adaptive-k] avg_k=%.2f k_hist:", (double)total_drafted / std::max(1, k_steps));
            for (int kk = 1; kk <= k_max; ++kk) std::printf(" k%d=%d", kk, k_hist[kk]);
            std::printf(" | ema_acc:");
            for (int d = 0; d < k_max; ++d) std::printf(" d%d=%.2f", d, policy.ema_acc(d));
            std::printf(" | ver_ms:");
            for (int m = 2; m <= k_max + 1; ++m) std::printf(" m%d=%.2f(%d)", m, cost.ver_ms(m), cost.samples(m));
            std::printf(" fixed=%.2f\n", cost.fixed_ms());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_session(xe2::Inkling2Engine& engine,
                                const std::vector<int>& prompt,
                                int prefill_chunk,
                                int max_tokens,
                                int suffix_k,
                                bool stop_on_eos,
                                const std::set<int>& eos_ids,
                                const xe2::SamplingParams& sp,
                                const std::string& dump_logits_path,
                                const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, false);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids) : out_tok;
            });
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && !io.budget_blocks_drafts()) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            next_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids) : next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_dspark_session(xe2::Inkling2Engine& engine,
                                       xe2::Inkling2DSparkDrafter& dspark,
                                       const std::vector<int>& prompt,
                                       int prefill_chunk,
                                       int max_tokens,
                                       int dspark_k,
                                       bool stop_on_eos,
                                       const std::set<int>& eos_ids,
                                       const xe2::SamplingParams& sp,
                                       const std::string& dump_logits_path,
                                       const SessionIO& io = {}) {
    require_no_thinking_budget(io, "Inkling-2 DSpark verify");
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + dspark_k) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, true);
        dspark.ingest_taps(chunk, pos);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, ingest_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k = std::min(dspark_k, std::min(7, remaining - 1));
        if (pos + 1 + k >= engine.max_seq_) {
            k = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k <= 0) {
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        std::vector<int>   q_ids[8];
        std::vector<float> q_probs[8];
        auto td0 = std::chrono::steady_clock::now();
        if (!do_sample) {
            dspark.propose(cur_tok, pos, k, draft_toks);
        } else {
            dspark.propose_sampled(cur_tok, pos, k, sp, sampler, draft_toks, q_ids, q_probs);
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            engine.read_all_logits(logits_host.data(), 1 + k);
            bool rejected = false;
            for (int i = 0; i < k; ++i) {
                const float* row = logits_host.data() + (size_t)i * vocab_size;
                int repl = 0;
                if (sampler.verify_draft_token_dist(row, vocab_size, draft_toks[i],
                                                    q_ids[i].data(), q_probs[i].data(), (int)q_ids[i].size(),
                                                    sp, repl)) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }

        if (!hit_eos && (int)gen.size() < max_tokens) {
            auto ti0 = std::chrono::steady_clock::now();
            dspark.ingest_taps(1 + n_acc, pos);
            auto ti1 = std::chrono::steady_clock::now();
            ingest_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dspark-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms ingest=%.2fms]",
                        dspark_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        ingest_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}



// How often a waiting HTTP thread re-checks whether its client is still there (see submit()).
static constexpr std::chrono::milliseconds kAbortProbeInterval{250};

// =========================================================================

// Prepare image identity and rotary coordinates before cache lookup, then encode only the suffix.
class Qwen4PromptVision {
    xe2::Qwen4VisionEncoder* encoder_ = nullptr;
    const std::vector<RequestImage>* images_ = nullptr;
    std::vector<xe2::Qwen4ImageCache::Embeddings> embeds_;

public:
    xe2::Qwen4VisionContext context;
    std::vector<xe2::Qwen4ImageKey> keys;

    Qwen4PromptVision() = default;

    Qwen4PromptVision(xe2::Qwen4VisionEncoder* encoder, const std::vector<int32_t>& prompt,
                      const std::vector<RequestImage>& images) : encoder_(encoder), images_(&images) {
        if (images.empty()) return;
        if (!encoder_) {
            throw std::runtime_error("Multimodal request received but Qwen4 vision encoder is not loaded");
        }
        const int32_t img_tok = encoder_->cfg_.image_token_id;
        std::vector<std::pair<int, int>> grids;
        grids.reserve(images.size());
        for (const auto& image : images) {
            int gh = 0, gw = 0, count = 0;
            std::string err;
            if (!encoder_->probe_image_tokens(image.bytes.data(), image.bytes.size(), gh, gw, count, err)) {
                throw std::runtime_error("Vision probe failed: " + err);
            }
            grids.emplace_back(gh, gw);
            keys.push_back({xe2::sha256_bytes(image.bytes), 0, count, gh, gw});
        }
        xe2::Qwen4MRoPEPlan plan;
        std::string err;
        if (!xe2::vision::compute_mrope_positions(prompt, grids, plan, err,
                                                 img_tok, encoder_->cfg_.spatial_merge_size)) {
            throw std::runtime_error("M-RoPE alignment failed: " + err);
        }
        size_t image_index = 0;
        for (size_t pos = 0; pos < prompt.size();) {
            if (prompt[pos] != img_tok) {
                ++pos;
                continue;
            }
            auto& key = keys.at(image_index++);
            key.prompt_pos = static_cast<int>(pos);
            context.spans.push_back({key.prompt_pos, key.num_tokens, nullptr});
            pos += key.num_tokens;
        }
        context.pos_t = std::move(plan.pos_t);
        context.pos_h = std::move(plan.pos_h);
        context.pos_w = std::move(plan.pos_w);
        context.mrope_delta = plan.mrope_delta;
    }

    void encode_suffix(int cached_tokens) {
        embeds_.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto& key = keys[i];
            if (key.prompt_pos + key.num_tokens <= cached_tokens) continue;
            const auto& image = (*images_)[i];
            std::string err;
            auto& embeds = embeds_[i];
            embeds = encoder_->prompt_embeddings(
                key.digest, image.bytes.data(), image.bytes.size(),
                key.grid_h, key.grid_w, key.num_tokens, err);
            if (!embeds) {
                throw std::runtime_error("Vision encode failed for image " + std::to_string(i) + ": " + err);
            }
            context.spans[i].embeds_bf16 = embeds->data();
        }
    }
};

template <typename EngineT>
static void put_qwen4_midprompt_snapshot(xe2::Q4PrefixCache& cache, EngineT& engine, xe2::Tier2CheckpointPlan& plan,
                                         const std::vector<int>& prompt, int len, int chunk_cap, bool with_mtp,
                                         std::span<const xe2::Qwen4ImageKey> images) {
    const int take = plan.checkpoint_len(len, chunk_cap);
    if (take <= 0 || !xe2::q4_image_prefix_boundary(images, take, with_mtp) ||
        engine.prefix_snapshot_bytes(take, with_mtp) > cache.max_bytes())
        return;
    try {
        std::vector<int32_t> prefix(prompt.begin(), prompt.begin() + take);
        const auto prefix_images = xe2::q4_prefix_images(images, take);
        std::vector<xe2::Qwen4ImageKey> imgs(prefix_images.begin(), prefix_images.end());
        engine.enqueue_async_prefix_entry(cache, std::move(prefix), with_mtp, plan.split_len_for(take), std::move(imgs));
    } catch (...) {}
}

static int run_verify_vision_ref(int device_idx, bool force_spirv,
                                 const std::string& kernel_dir,
                                 const std::string& vision_path,
                                 const std::string& model_dir,
                                 const std::string& png_path,
                                 const std::string& ref_path,
                                 xe2::VisionWeightResidency residency) {
    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;
    xe2::Qwen4VisionEncoder enc(l0, kernel_dir, vision_path, model_dir, residency);

    std::ifstream ifs(png_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open test image: " + png_path);
    std::vector<uint8_t> img_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    std::ifstream rfs(ref_path, std::ios::binary);
    if (!rfs) throw std::runtime_error("Cannot open reference fixture: " + ref_path);
    int32_t hdr[5] = {};
    rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int ref_gh = hdr[0], ref_gw = hdr[1], ref_np = hdr[2], ref_nm = hdr[3], ref_od = hdr[4];
    std::vector<float> ref_pv((size_t)ref_np * 1536u);
    std::vector<float> ref_pe((size_t)ref_np * 1152u);
    std::vector<float> ref_b0((size_t)ref_np * 1152u);
    std::vector<float> ref_mg((size_t)ref_nm * (size_t)ref_od);
    rfs.read(reinterpret_cast<char*>(ref_pv.data()), (std::streamsize)(ref_pv.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_pe.data()), (std::streamsize)(ref_pe.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_b0.data()), (std::streamsize)(ref_b0.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_mg.data()), (std::streamsize)(ref_mg.size() * sizeof(float)));

    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0, gh = 0, gw = 0;
    std::vector<uint8_t> rgb, resized;
    std::string err;
    if (!xe2::vision::decode_image_rgb(img_bytes.data(), img_bytes.size(), src_w, src_h, rgb, err))
        throw std::runtime_error(err);
    if (!xe2::vision::smart_resize(src_h, src_w, enc.cfg_.patch_size * enc.cfg_.spatial_merge_size,
                                   enc.cfg_.min_pixels, enc.cfg_.max_pixels, dst_h, dst_w, err))
        throw std::runtime_error(err);
    xe2::vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);
    std::vector<uint16_t> patches_bf16;
    std::vector<float> patches_f32;
    xe2::vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, enc.cfg_, gh, gw, patches_bf16, &patches_f32);
    if (gh != ref_gh || gw != ref_gw) {
        throw std::runtime_error("Grid mismatch vs fixture");
    }

    auto calc_cos = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double x = a[i], y = b[i];
            dot += x * y; na += x * x; nb += y * y;
            double d = std::fabs(x - y);
            if (d > max_abs) max_abs = d;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    double pv_max = 0.0;
    double pv_cos = calc_cos(patches_f32, ref_pv, pv_max);

    std::vector<uint16_t> out_bf16;
    std::vector<float> dbg_pe, dbg_b0;
    auto t0 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16, &dbg_pe, &dbg_b0);
    auto t1 = std::chrono::steady_clock::now();
    auto t2 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16);
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> out_f32(out_bf16.size());
    for (size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = xe2::vision::bf16_to_f32_host(out_bf16[i]);

    double pe_max = 0.0, b0_max = 0.0, mg_max = 0.0;
    double pe_cos = calc_cos(dbg_pe, ref_pe, pe_max);
    double b0_cos = calc_cos(dbg_b0, ref_b0, b0_max);
    double mg_cos = calc_cos(out_f32, ref_mg, mg_max);

    std::printf("[V1 vision-verify] grid=%dx%d (%d patches -> %d tokens) first=%.2f ms warm=%.2f ms\n",
                gh, gw, ref_np, ref_nm, first_ms, warm_ms);
    std::printf("  patchify : cos=%.8f max_abs=%.6f\n", pv_cos, pv_max);
    std::printf("  pos_embed: cos=%.8f max_abs=%.6f\n", pe_cos, pe_max);
    std::printf("  block0   : cos=%.8f max_abs=%.6f\n", b0_cos, b0_max);
    std::printf("  merged   : cos=%.8f max_abs=%.6f (gate >= 0.9999)\n", mg_cos, mg_max);
    return (mg_cos >= 0.9999) ? 0 : 1;
}

// Startup line for a loaded vision encoder. Under vram it is the historical report of the resident weight VRAM;
// under ram the weights sit in host RAM and the auto-sizers reserved room for one encode's transient instead.
static void print_vision_enabled(const xe2::Qwen4VisionEncoder& enc, double weights_vram_mib, uint64_t reserve_bytes) {
    if (enc.residency() == xe2::VisionWeightResidency::HostRam) {
        std::printf("[vision] enabled (residency=ram: %.1f MiB of weights in host RAM, %.1f MiB of weight VRAM, %.1f MiB reserved for one encode)\n",
                    (double)enc.host_weight_bytes() / 1048576.0, weights_vram_mib, (double)reserve_bytes / 1048576.0);
        return;
    }
    std::printf("[vision] enabled (%.1f MiB weights + ~0.15 GiB scratch = ~1.0 GiB VRAM)\n", weights_vram_mib);
}

// Continuous Batching Scheduler for Qwen4-35B-A3B (--max-concurrent C)
// Single GPU thread owns EngineT (Qwen4Engine or Qwen4TPGroup); HTTP threads
// enqueue requests and stream SSE tokens concurrently with zero cross-slot bleed!
// =========================================================================
template <typename EngineT>
class Qwen4BatchScheduler {
public:
    struct Job {
        GenerateRequest req;
        Qwen4PromptVision vision;
        TokenCallback on_token;
        std::promise<GenerateStats> done;
        int slot_id = -1;
        int prefill_pos = 0;
        int cached_tokens = 0;
        PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
        int cache_miss_pos = -1;
        std::string cache_miss_reason;
        int cur_pos = 0;
        int cur_tok = 0;
        int completion_tokens = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_batched_steps = 0;
        int spec_rounds = 0;
        xe2::Qwen4DFlash2Drafter* dflash = nullptr;
        xe2::Qwen4AdaptiveK dflash_policy;
        bool prefilling = true;
        bool finished = false;
        bool mtp_ready = false;
        bool mtp_primed = false;
        std::vector<int> mtp_last_toks;
        std::vector<int> mtp_last_pos;
        std::string finish_reason = "stop";
        std::chrono::steady_clock::time_point t_enqueued;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_dec0;
        double prefill_ms = 0.0;
        xe2::Sampler sampler;
        // P1-9: Decoupled per-job token queue so slow HTTP SSE sockets NEVER block the GPU worker thread!
        std::mutex q_mu;
        std::condition_variable q_cv;
        struct ReportedToken {
            int id = -1;
            std::optional<xe2::TokenLogprobInfo> logprobs;
        };
        std::deque<ReportedToken> tok_queue;
        bool stream_closed = false;
        bool streamed_token = false;
        std::atomic<bool> cancelled{false};
        std::exception_ptr err;
        GenerateStats final_stats;
        bool has_stats = false;
        // Sampling needs the whole vocabulary: the GPU top-64 path is exact only for 0 < top_k <= 64.
        bool full_vocab = false;
        xe2::ThinkingBudget thinking_budget;
        // Chunk split + mid-prompt checkpoints of this job's prefill (Tier-2 prefix cache).
        xe2::Tier2CheckpointPlan tier2;
        xe2::Q4DFlashIngestTracker df_ingest;

        void record_generated_token() {
            ++completion_tokens;
            if (req.on_generated_token) req.on_generated_token();
        }

        bool enqueue_token(int tid) {
            if (cancelled.load(std::memory_order_relaxed)) return false;
            std::lock_guard<std::mutex> lk(q_mu);
            if (cancelled.load(std::memory_order_relaxed)) return false;
            auto& item = tok_queue.emplace_back();
            streamed_token = true;
            item.id = tid;
            if (const auto* report = sampler.logprobs(req.sampling)) item.logprobs = *report;
            q_cv.notify_one();
            return true;
        }
        void finish_with_stats(const GenerateStats& st) {
            std::lock_guard<std::mutex> lk(q_mu);
            final_stats = st;
            has_stats = true;
            stream_closed = true;
            q_cv.notify_one();
        }
        void finish_with_error(std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(q_mu);
            err = ep;
            stream_closed = true;
            q_cv.notify_one();
        }

        Job(const GenerateRequest& r, TokenCallback cb)
            : req(r), on_token(std::move(cb)), sampler(r.sampling, r.prompt_ids) {
            // top_k 0 (disabled) or > 64 must not be silently truncated to the top 64 candidates.
            full_vocab = (r.structured != nullptr) || (r.sampling.needs_cpu_selection() && !r.sampling.uses_gpu_topk());
            thinking_budget = r.thinking_budget;
        }
    };

    EngineT& engine_;
    int max_slots_;
    int prefill_chunk_;
    int prefill_layer_slice_ = 0;
    int mtp_k_;
    xe2::Qwen4InterleavePolicy interleave_;
    xe2::PrefillSliceState active_slice_;
    std::shared_ptr<Job> sliced_job_;
    int sliced_eff_chunk_ = 0;
    bool sliced_is_last_ = false;
    std::set<int> eos_ids_;
    xe2::Q4PrefixCache* prefix_cache_ = nullptr;
    xe2::Qwen4VisionEncoder* vision_encoder_ = nullptr;
    std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafters_;
    int dflash_k_;
    xe2::SwarmRoundState swarm_state_;
    std::vector<xe2::Q4LiveSlotState> slot_live_;
    uint64_t slot_tick_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::atomic<uint64_t> kv_pool_exhausted_{0};

    // rows x vocab logits of the current speculative round. Grows only: a fresh vector per round would zero-fill
    // 8..30 MiB before the readback overwrites it.
    std::vector<float> round_logits_;

    float* read_round_logits(int rows) {
        const size_t n = (size_t)rows * (size_t)engine_.cfg_.vocab_size;
        if (round_logits_.size() < n) round_logits_.resize(n);
        engine_.read_all_logits(round_logits_.data(), rows);
        return round_logits_.data();
    }

    bool stop_ = false;
    std::thread worker_;

    Qwen4BatchScheduler(EngineT& engine, int max_slots, int prefill_chunk, int mtp_k,
                        const std::set<int>& eos_ids, xe2::Q4PrefixCache* prefix_cache = nullptr,
                        xe2::Qwen4VisionEncoder* vision_encoder = nullptr, int decode_steps_per_prefill = 1,
                        std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafters = {}, int dflash_k = 0,
                        int prefill_layer_slice = 0)
        : engine_(engine), max_slots_(std::min(max_slots, 32)),
          prefill_chunk_(prefill_chunk), prefill_layer_slice_(prefill_layer_slice), mtp_k_(mtp_k),
          interleave_{std::max(1, decode_steps_per_prefill)}, eos_ids_(eos_ids),
          prefix_cache_(prefix_cache), vision_encoder_(vision_encoder),
          drafters_(drafters), dflash_k_(dflash_k), slot_live_((size_t)std::min(max_slots, 32)) {
        if (prefill_layer_slice_ < 0 || prefill_layer_slice_ > xe2::kQ4MaxLayerSlice) {
            throw std::runtime_error("Fail-closed: --prefill-layer-slice must be in 0.." +
                                     std::to_string(xe2::kQ4MaxLayerSlice));
        }
        if (prefill_layer_slice_ > 0 && prefill_layer_slice_ > engine_.cfg_.num_layers) {
            throw std::runtime_error("Fail-closed: --prefill-layer-slice (" + std::to_string(prefill_layer_slice_) +
                                     ") exceeds model num_layers (" + std::to_string(engine_.cfg_.num_layers) + ")");
        }
        if (drafters_[0] && (max_slots_ > xe2::kSwarmMaxSlots || engine_.max_decode_batch_ < max_slots_)) {
            throw std::runtime_error("Fail-closed: batched --dflash needs " + std::to_string(max_slots_) +
                                     " slot(s) <= " + std::to_string(xe2::kSwarmMaxSlots) + " and <= the decode batch (" +
                                     std::to_string(engine_.max_decode_batch_) + ")");
        }
        engine_.init_slot_pool(max_slots_);
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~Qwen4BatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    uint64_t kv_pool_exhausted() const { return kv_pool_exhausted_.load(std::memory_order_relaxed); }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        int kv_capacity = 0;
        if (engine_.kv_unified()) {
            kv_capacity = engine_.kv_pool_capacity_tokens();
            if (kv_capacity > 0 && req.prompt_ids.size() >= (size_t)kv_capacity) {
                const std::string msg = kv_pool_prompt_rejection_message(req, kv_capacity);
                std::fprintf(stderr, "[KV-POOL] admission rejected: prompt=%zu tokens, largest request the pool holds=%d tokens\n",
                             req.prompt_ids.size(), kv_capacity);
                throw std::runtime_error(msg);
            }
        }
        auto job = std::make_shared<Job>(req, std::move(cb));
        // Generation stops where the pool would run out for this request alone (finish_reason "length"),
        // so an admitted request never fails on a page it was promised. The HTTP layer clamps the same way.
        if (kv_capacity > 0) {
            const int room = kv_capacity - (int)req.prompt_ids.size();
            if (job->req.max_tokens > room) job->req.max_tokens = room;
        }
        job->t_enqueued = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.push_back(job);
        }
        cv_.notify_one();
        auto cancel_and_wait = [&]() -> GenerateStats {
            job->cancelled.store(true, std::memory_order_relaxed);
            // Wait for GPU thread to release slot cleanly before returning!
            std::unique_lock<std::mutex> lk(job->q_mu);
            job->q_cv.wait(lk, [&]() { return job->stream_closed; });
            if (job->err) std::rethrow_exception(job->err);
            return job->final_stats;
        };
        // Drain token queue on the HTTP thread so slow network writes never stall the GPU thread (P1-9)!
        while (true) {
            typename Job::ReportedToken token;
            bool got_tok = false;
            {
                std::unique_lock<std::mutex> lk(job->q_mu);
                // While the job is queued or prefilling no token ever arrives, so this periodic wake is
                // the only place a client that dropped before its first token can be noticed.
                bool ready = job->q_cv.wait_for(lk, kAbortProbeInterval,
                                                [&]() { return !job->tok_queue.empty() || job->stream_closed; });
                if (!ready && job->tok_queue.empty() && !job->stream_closed) {
                    std::function<bool()> probe = req.abort_probe;
                    lk.unlock();
                    bool gone = false;
                    try {
                        gone = probe && probe();
                    } catch (...) {
                        gone = true;
                    }
                    if (gone) return cancel_and_wait();
                    continue;
                }
                if (!job->tok_queue.empty()) {
                    token = std::move(job->tok_queue.front());
                    job->tok_queue.pop_front();
                    got_tok = true;
                } else if (job->stream_closed) {
                    if (job->err) std::rethrow_exception(job->err);
                    return job->final_stats;
                }
            }
            if (got_tok && job->on_token) {
                bool keep = false;
                try {
                    keep = job->on_token(token.id, token.logprobs ? &*token.logprobs : nullptr);
                } catch (...) {
                    job->cancelled.store(true, std::memory_order_relaxed);
                    throw;
                }
                if (!keep) return cancel_and_wait();
            }
        }
    }

private:
    static int kv_pool_job_headroom_tokens(const Job& j, int max_seq) {
        const int64_t prompt = (int64_t)j.req.prompt_ids.size();
        const int64_t max_tokens = std::max(1, j.req.max_tokens);
        return (int)std::clamp<int64_t>(prompt + max_tokens, 0, (int64_t)max_seq);
    }

    static std::string kv_pool_prompt_rejection_message(const GenerateRequest& req, int capacity) {
        return "Unified KV pool cannot admit this request: the prompt is " + std::to_string(req.prompt_ids.size()) +
               " tokens and the largest request the pool can hold is " + std::to_string(capacity) +
               " tokens (prompt + generation); reduce the prompt/context, use --kv-quant int8 or int4, "
               "reduce --max-concurrent, or increase --kv-pool-mb";
    }

    // Every job's lifetime claim on the pool (see src/kv_pool_admission.hpp).
    std::vector<xe2::KvSlotTarget> kv_active_targets(const std::vector<std::shared_ptr<Job>>& active) const {
        std::vector<xe2::KvSlotTarget> out;
        out.reserve(active.size());
        for (const auto& aj : active) out.push_back({aj->slot_id, kv_pool_job_headroom_tokens(*aj, engine_.max_seq_), false});
        return out;
    }

    static std::optional<xe2::Q4KvPoolExhausted> kv_pool_exhausted_of(std::exception_ptr ep) {
        try {
            if (ep) std::rethrow_exception(ep);
        } catch (const xe2::Q4KvPoolExhausted& e) {
            return e;
        } catch (...) {
        }
        return std::nullopt;
    }

    bool handle_kv_pool_exhaustion(std::vector<std::shared_ptr<Job>>& active, std::vector<int>& free_slots,
                                   std::exception_ptr ep) {
        const auto ex = kv_pool_exhausted_of(ep);
        if (!ex) return false;
        kv_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
        const int offending_slot = ex->slot_id;
        if (active.empty()) {
            std::fprintf(stderr, "[KV-POOL] exhaustion with no active request: %s\n", ex->what());
            return false;
        }

        // Fail the request that needed the pages and keep the rest. Failing any other one lets new arrivals
        // replace it, and the request that cannot grow then never advances and never gets an error.
        size_t remove_idx = 0;
        while (remove_idx < active.size() && active[remove_idx]->slot_id != offending_slot) ++remove_idx;
        if (remove_idx == active.size()) return false;
        auto victim = active[remove_idx];
        std::fprintf(stderr,
            "[KV-POOL] exhaustion slot=%d needed=%d tokens (+%llu chunks) free=%llu/%llu chunks active=%zu; failing slot=%d progress=%d+%d streamed=%s\n",
            offending_slot, ex->needed_tokens, (unsigned long long)ex->needed_chunks, (unsigned long long)ex->free_chunks,
            (unsigned long long)ex->max_chunks, active.size(),
            victim->slot_id, victim->prefill_pos, victim->completion_tokens, victim->streamed_token ? "yes" : "no");
        try {
            finish_job(victim, free_slots, ep);
        } catch (...) {
            return false;
        }
        active.erase(active.begin() + (ptrdiff_t)remove_idx);
        return true;
    }

    void finish_job(std::shared_ptr<Job>& j, std::vector<int>& free_slots, std::exception_ptr error = {}) {
        if (sliced_job_ && sliced_job_->slot_id == j->slot_id) {
            active_slice_.abort();
            sliced_job_.reset();
            engine_.abort_prefill_layer_slice();
        }
        engine_.drain_deferred();
        engine_.flush_async_prefix_entry();
        if (error) {
            slot_live_[(size_t)j->slot_id].invalidate();
            free_slots.push_back(j->slot_id);
            j->finish_with_error(error);
            return;
        }
        auto now = std::chrono::steady_clock::now();
        if (j->slot_id >= 0 && j->slot_id < (int)slot_live_.size()) {
            slot_live_[(size_t)j->slot_id].last_used_tick = ++slot_tick_;
            if (j->prefilling) {
                slot_live_[(size_t)j->slot_id].invalidate();
            } else if (j->mtp_ready && !j->mtp_last_toks.empty() && slot_live_[(size_t)j->slot_id].valid) {
                try {
                    engine_.select_slot(j->slot_id);
                    engine_.copy_slot_mtp_h(j->slot_id, (int)j->mtp_last_toks.size());
                    engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                        (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                } catch (...) {
                    slot_live_[(size_t)j->slot_id].has_mtp = false;
                }
            }
        }
        GenerateStats st;
        st.prompt_tokens = (int)j->req.prompt_ids.size();
        st.cached_tokens = j->cached_tokens;
        st.prefill_tokens = j->prefill_pos - j->cached_tokens;
        st.prefix_result = j->prefix_result;
        st.cache_miss_pos = j->cache_miss_pos;
        st.cache_miss_reason = j->cache_miss_reason;
        st.completion_tokens = j->completion_tokens;
        st.prefill_ms = j->prefilling
                        ? std::chrono::duration<double, std::milli>(now - j->t_start).count()
                        : j->prefill_ms;
        st.decode_ms = (j->completion_tokens > 1)
                       ? std::chrono::duration<double, std::milli>(now - j->t_dec0).count()
                       : 0.0;
        st.spec_drafted = j->spec_drafted;
        st.spec_accepted = j->spec_accepted;
        st.spec_batched_steps = j->spec_batched_steps;
        st.spec_rounds = j->spec_rounds;
        st.finish_reason = j->finish_reason;
        free_slots.push_back(j->slot_id);
        j->finish_with_stats(st);
        xe2::host_profile_report("scheduler window");
    }

    void save_dflash_snapshot(Job& job, int len) {
        auto& df = *job.dflash;
        if (len <= 0 || !xe2::q4_image_prefix_boundary(job.vision.keys, len, false) ||
            engine_.prefix_snapshot_bytes(len, false) + df.kv_snapshot_bytes(len) > prefix_cache_->max_bytes()) return;
        try {
            auto entry = engine_.capture_prefix_prefix(job.req.prompt_ids, len, false);
            const auto images = xe2::q4_prefix_images(job.vision.keys, len);
            entry->images.assign(images.begin(), images.end());
            entry->split_len = job.tier2.split_len_for(len);
            entry->has_dflash = true;
            df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, len);
            prefix_cache_->put(std::move(entry));
        } catch (...) {
            // Snapshotting is opportunistic; the live request can still finish.
        }
    }

    bool run_dflash_round(std::vector<std::shared_ptr<Job>>& active, const std::vector<size_t>& indices,
                          std::vector<int>& free_slots) requires std::is_same_v<EngineT, xe2::Qwen4Engine> {
        const int slots = (int)indices.size();
        if (slots < 1 || slots > xe2::kSwarmMaxSlots) return false;
        const int drafting_slots = (int)std::count_if(indices.begin(), indices.end(),
                                                      [&](size_t i) { return active[i]->dflash != nullptr; });
        if (!drafting_slots) return false;

        const uint64_t rec0 = engine_.graph_records();
        const auto t_round0 = std::chrono::steady_clock::now();

        constexpr int max_rows = xe2::kMaxMultiSlotVerifyM;
        constexpr int max_draft_k = xe2::kSwarmMaxDraftK;
        constexpr int max_lanes = xe2::kSwarmMaxSlots;
        struct Draft {
            int row = 0;
            int k = 0;
            int k_prop = 0;
            int selector_k = 0;
            std::array<int, max_draft_k * 64> ids;
            std::array<float, max_draft_k * 64> probs;
        };
        std::array<Draft, max_lanes> drafts;
        std::array<int, max_rows> slot_ids{}, tokens{}, positions{}, next{};
        std::array<int, max_rows * 64> topk_ids{};
        std::array<float, max_rows * 64> topk_vals{};

        // Row budget: anchor per slot + k_i drafts, sum(1 + k_i) <= min(max_decode_batch_, 32).
        std::array<int8_t, max_lanes> k_want;
        k_want.fill(-1);
        for (int i = 0; i < slots; ++i) {
            const auto& j = *active[indices[i]];
            if (!j.dflash) continue;
            const int k = j.thinking_budget.must_force_close() ? 0
                        : std::min({dflash_k_, j.dflash->max_draft(), max_draft_k,
                                    j.req.max_tokens - j.completion_tokens - 1, engine_.max_seq_ - j.cur_pos - 2});
            k_want[i] = (int8_t)std::max(0, k);
        }
        const auto plan = xe2::plan_swarm_round(xe2::SwarmCaps{}, engine_.max_decode_batch_,
                                                (uint16_t)((1u << slots) - 1u), k_want, swarm_state_);
        if (plan.rows == 0) return false;
        int rows = 0;
        bool need_topk = false, need_full_vocab = false;

        // Phase 1: submit all active slots' drafter propose graphs onto the replay queue behind ONE sync.
        bool any_propose_ran = false;
        bool any_async_propose = false;
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            auto& draft = drafts[i];
            if (auto* df = j.dflash) {
                const int k = plan.k_plan[i];
                if (k > 0) {
                    draft.k_prop = k;
                    draft.selector_k = df->cfg().selector_top_k;
                    any_propose_ran = true;
                    if (df->propose_submit(j.cur_tok, j.cur_pos, k)) {
                        any_async_propose = true;
                    }
                }
            }
        }
        if (any_async_propose) {
            // Completing all submitted propose graphs also completes any deferred commit/ingest ahead of them.
            engine_.sync_replay_queue();
        } else if (!any_propose_ran) {
            // No propose ran on the replay queue: drain any deferred commit/ingest before target verify.
            engine_.drain_deferred();
        }

        // Phase 2: finish host selector sampling and pack the unified verify batch.
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            auto& draft = drafts[i];
            draft.row = rows;
            tokens[rows] = j.cur_tok;
            if (draft.k_prop > 0) {
                auto* df = j.dflash;
                std::array<float, max_draft_k> confidence{};
                df->propose_finish(draft.k_prop, xe2::structured_draft_sampling(j.req.sampling, j.req.structured.get()),
                                   j.sampler, tokens.data() + rows + 1,
                                   draft.ids.data(), draft.probs.data(), df->adaptive_k() ? confidence.data() : nullptr);
                draft.k = df->adaptive_k() ? j.dflash_policy.choose(confidence.data(), draft.k_prop, df->verify_cost())
                                           : draft.k_prop;
            }
            for (int d = 0; d <= draft.k; ++d) {
                slot_ids[rows + d] = j.slot_id;
                positions[rows + d] = j.cur_pos + d;
            }
            rows += 1 + draft.k;
            need_topk |= j.req.sampling.needs_cpu_selection() && !j.full_vocab;
            need_full_vocab |= j.full_vocab;
        }

        const auto t_ver0 = std::chrono::steady_clock::now();
        if (slots == 1) {
            engine_.select_slot(slot_ids[0]);
            engine_.forward_batch(tokens.data(), positions.data(), rows, next.data(), true, nullptr, true, need_topk);
        } else {
            engine_.forward_slots_batch(slot_ids.data(), tokens.data(), positions.data(), rows, next.data(), need_topk, true);
        }
        const auto t_ver1 = std::chrono::steady_clock::now();
        if (need_topk) engine_.read_topk_logits(rows, 64, topk_vals.data(), topk_ids.data());
        const int vocab = engine_.cfg_.vocab_size;
        float* logits = need_full_vocab ? read_round_logits(rows) : nullptr;

        int active_drafting = 0;
        for (int i = 0; i < slots; ++i) active_drafting += (drafts[i].k > 0) ? 1 : 0;
        const bool shared_verify = (slots >= 2 && active_drafting >= 2);
        std::array<bool, max_lanes> finished{};
        std::array<std::exception_ptr, max_lanes> errors{};
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            const auto& draft = drafts[i];
            const auto& sp = j.req.sampling;
            int accepted = 0;
            int bonus = 0;
            try {
                const xe2::HostScope accept_phase(xe2::HostPhase::Accept);
                if (j.req.structured) {
                    const auto verdict = xe2::verify_structured_draft_tokens(j.sampler, logits + (size_t)draft.row * vocab, vocab,
                        tokens.data() + draft.row + 1, draft.k, sp, *j.req.structured, eos_ids_, &j.thinking_budget);
                    accepted = verdict.accepted;
                    bonus = verdict.bonus;
                } else {
                    for (; accepted < draft.k; ++accepted) {
                        const int row = draft.row + accepted;
                        const int candidate = tokens[row + 1];
                        const size_t q = (size_t)accepted * draft.selector_k;
                        bool match = false;
                        if (!sp.needs_cpu_selection()) {
                            bonus = next[row];
                            match = bonus == candidate;
                        } else if (j.full_vocab) {
                            match = j.sampler.verify_draft_token_dist(logits + (size_t)row * vocab,
                                vocab, candidate, draft.ids.data() + q, draft.probs.data() + q, draft.selector_k, sp, bonus);
                        } else {
                            match = j.sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)row * 64,
                                topk_ids.data() + (size_t)row * 64, 64, candidate, draft.ids.data() + q,
                                draft.probs.data() + q, draft.selector_k, sp, bonus);
                        }
                        if (!match) break;
                    }
                    if (accepted == draft.k) {
                        const int row = draft.row + accepted;
                        if (j.thinking_budget.must_force_close()) {
                            bonus = j.thinking_budget.forced_close_token();
                        } else if (!sp.needs_cpu_selection()) {
                            bonus = next[row];
                        } else if (j.full_vocab) {
                            bonus = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                        } else {
                            bonus = j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                              topk_ids.data() + (size_t)row * 64, 64, sp);
                        }
                    }
                }
            } catch (...) {
                finished[i] = true;
                errors[i] = std::current_exception();
                continue;
            }

            if (!j.req.structured) j.thinking_budget.apply_verify(tokens.data() + draft.row + 1, accepted, bonus);
            auto& live = slot_live_[j.slot_id];
            const int n_commit = 1 + accepted;
            engine_.select_slot(j.slot_id);
            const bool defer = j.dflash && j.dflash->async_commit();
            engine_.commit_verify(tokens.data() + draft.row, j.cur_pos, n_commit, defer, draft.row);
            if (j.dflash) {
                j.dflash->ingest_context(j.cur_pos, n_commit, draft.row, defer);
                j.dflash_policy.observe(draft.k, accepted);
            }
            if (live.valid) live.tokens.insert(live.tokens.end(), tokens.data() + draft.row,
                                               tokens.data() + draft.row + n_commit);
            j.cur_pos += n_commit;
            j.cur_tok = bonus;
            j.spec_drafted += draft.k;
            j.spec_accepted += accepted;
            j.spec_batched_steps += shared_verify;
            if (draft.k > 0) j.spec_rounds += 1;
            for (int d = 0; d <= accepted; ++d) {
                const int token = d < accepted ? tokens[draft.row + d + 1] : bonus;
                j.record_generated_token();
                const bool eos = j.req.stop_on_eos && eos_ids_.count(token) > 0;
                const bool keep = !eos && j.enqueue_token(token);
                const bool length = j.completion_tokens >= j.req.max_tokens ||
                                    (d == accepted && j.cur_pos >= engine_.max_seq_);
                if (eos || !keep || length) {
                    // A client may stop in the middle of a verified span. Never reuse its undelivered suffix.
                    if (d < accepted || (!keep && !eos)) live.invalidate();
                    j.finish_reason = !eos && length ? "length" : "stop";
                    finished[i] = true;
                    break;
                }
            }
        }
        const auto t_round1 = std::chrono::steady_clock::now();
        if (slots == 1 && drafts[0].k > 0 && active[indices[0]]->dflash && !finished[0]) {
            const double verify_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
            const double fixed_ms = std::chrono::duration<double, std::milli>((t_ver0 - t_round0) + (t_round1 - t_ver1)).count();
            // A step that recorded a command list is not a timing sample.
            if (engine_.graph_records() == rec0) active[indices[0]]->dflash->verify_cost().observe(rows, verify_ms, fixed_ms);
        }
        // Deferred commits/ingests stay pipelined on the replay queue into the next round's propose_submit();
        // finish_job / admission / prefill / non-DFlash fallback drain explicitly when leaving DFlash rounds.
        for (int i = slots - 1; i >= 0; --i) {
            if (!finished[i]) continue;
            finish_job(active[indices[i]], free_slots, errors[i]);
            active.erase(active.begin() + indices[i]);
        }
        return true;
    }

    // Batched multi-slot native MTP (C = 1..8, TP=1 & TP=2): drafts K per MTP-ready slot within the
    // kQ4ExactVerifyRows = 16 exact verify rows (e.g. C=3 K=3 -> 12 rows, C=4 K=3 -> 16, C=8 K=3 -> K=1, 16),
    // verifies all slots in ONE forward_slots_batch(..., verify=true) call, and commits accepted spans.
    bool run_mtp_round(std::vector<std::shared_ptr<Job>>& active, const std::vector<size_t>& indices,
                       std::vector<int>& free_slots) {
        if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
            (void)active; (void)indices; (void)free_slots;
            return false;
        } else {
        if (mtp_k_ <= 0 || !engine_.cfg_.has_mtp) return false;
        const int slots = (int)indices.size();
        const int max_mtp_slots = std::min(engine_.max_decode_batch_, xe2::kQ4ExactVerifyRows) / 2;
        if (slots < 1 || slots > max_mtp_slots) return false;
        int mtp_slots = 0, primed_slots = 0;
        for (size_t idx : indices) {
            if (active[idx]->mtp_ready) {
                ++mtp_slots;
                if (active[idx]->mtp_primed) ++primed_slots;
            }
        }
        if (mtp_slots == 0) return false;

        constexpr int max_rows = 32;
        constexpr int max_draft_k = 7;
        struct Draft {
            int row = 0;
            int k = 0;
            bool sample_draft = false;
            std::array<std::vector<int>, max_draft_k> q_ids;
            std::array<std::vector<float>, max_draft_k> q_probs;
        };
        std::vector<Draft> drafts((size_t)slots);
        std::array<int, max_rows> slot_ids{}, tokens{}, positions{}, next{};
        std::array<int, max_rows * 64> topk_ids{};
        std::array<float, max_rows * 64> topk_vals{};
        const int vocab = engine_.cfg_.vocab_size;
        std::vector<float> draft_full_logits;
        const int cap = xe2::q4_spec_draft_cap(engine_.max_decode_batch_, slots, primed_slots);
        int rows = 0;
        bool need_topk = false, need_full_vocab = false;

        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            auto& draft = drafts[(size_t)i];
            draft.row = rows;
            tokens[rows] = j.cur_tok;
            const bool do_sample = j.req.sampling.needs_cpu_selection();
            if (j.mtp_ready && j.mtp_primed) {
                const int remaining = j.req.max_tokens - j.completion_tokens;
                const int k_want = (j.thinking_budget.must_force_close() || j.req.sampling.reports_logprobs())
                                   ? 0 : std::min({cap, mtp_k_, max_draft_k, remaining - 1, engine_.max_seq_ - j.cur_pos - 2});
                engine_.select_slot(j.slot_id);
                engine_.copy_slot_mtp_h(j.slot_id, (int)j.mtp_last_toks.size());
                if (k_want > 0) {
                    draft.k = k_want;
                    draft.sample_draft = do_sample && !j.req.sampling.has_penalties() && !j.req.structured;
                    int d0_g = 0;
                    engine_.mtp_forward(j.mtp_last_toks.data(), j.mtp_last_pos.data(),
                                        (int)j.mtp_last_toks.size(), true, &d0_g, true, draft.sample_draft);
                    if (!draft.sample_draft) {
                        tokens[rows + 1] = d0_g;
                    } else if (j.full_vocab) {
                        if ((int)draft_full_logits.size() < vocab) draft_full_logits.resize((size_t)vocab);
                        engine_.read_all_logits(draft_full_logits.data(), 1);
                        tokens[rows + 1] = j.sampler.sample_one(draft_full_logits.data(), vocab, j.req.sampling);
                    } else {
                        engine_.read_topk_logits(1, 64, topk_vals.data(), topk_ids.data());
                        tokens[rows + 1] = j.sampler.sample_topk_with_probs(topk_vals.data(), topk_ids.data(), 64,
                                                                            j.req.sampling, draft.q_ids[0], draft.q_probs[0]);
                    }
                    for (int d = 1; d < k_want; ++d) {
                        int dp = j.cur_pos + d - 1, dt = tokens[rows + d], dg = 0;
                        engine_.mtp_forward(&dt, &dp, 1, false, &dg, true, draft.sample_draft);
                        if (!draft.sample_draft) {
                            tokens[rows + 1 + d] = dg;
                        } else if (j.full_vocab) {
                            engine_.read_all_logits(draft_full_logits.data(), 1);
                            tokens[rows + 1 + d] = j.sampler.sample_one(draft_full_logits.data(), vocab, j.req.sampling);
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_ids.data());
                            tokens[rows + 1 + d] = j.sampler.sample_topk_with_probs(topk_vals.data(), topk_ids.data(), 64,
                                                                                    j.req.sampling, draft.q_ids[d], draft.q_probs[d]);
                        }
                    }
                } else {
                    // Keep MTP KV state synchronized even on a k=0 step.
                    engine_.mtp_forward(j.mtp_last_toks.data(), j.mtp_last_pos.data(),
                                        (int)j.mtp_last_toks.size(), true, nullptr, false, false);
                }
            }
            for (int d = 0; d <= draft.k; ++d) {
                slot_ids[rows + d] = j.slot_id;
                positions[rows + d] = j.cur_pos + d;
            }
            rows += 1 + draft.k;
            need_topk |= (do_sample || j.req.structured != nullptr) && !j.full_vocab;
            need_full_vocab |= j.full_vocab;
        }

        if (slots == 1) {
            engine_.select_slot(slot_ids[0]);
            engine_.forward_batch(tokens.data(), positions.data(), rows, next.data(), true, nullptr, true, need_topk);
        } else {
            engine_.forward_slots_batch(slot_ids.data(), tokens.data(), positions.data(), rows, next.data(), need_topk, true);
        }
        if (need_topk) engine_.read_topk_logits(rows, 64, topk_vals.data(), topk_ids.data());
        float* logits = need_full_vocab ? read_round_logits(rows) : nullptr;

        const bool shared_verify = (slots > 1);
        std::vector<bool> finished((size_t)slots, false);
        std::vector<std::exception_ptr> errors((size_t)slots);
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            const auto& draft = drafts[(size_t)i];
            const auto& sp = j.req.sampling;
            const bool do_sample = sp.needs_cpu_selection();
            int accepted = 0;
            int bonus = 0;
            try {
                const xe2::HostScope accept_phase(xe2::HostPhase::Accept);
                if (j.req.structured) {
                    const auto verdict = xe2::verify_structured_draft_tokens(j.sampler, logits + (size_t)draft.row * vocab, vocab,
                        tokens.data() + draft.row + 1, draft.k, sp, *j.req.structured, eos_ids_, &j.thinking_budget);
                    accepted = verdict.accepted;
                    bonus = verdict.bonus;
                } else {
                    for (; accepted < draft.k; ++accepted) {
                        const int row = draft.row + accepted;
                        const int candidate = tokens[row + 1];
                        bool match = false;
                        if (!do_sample) {
                            bonus = next[row];
                            match = (bonus == candidate);
                        } else if (!draft.sample_draft) {
                            int target = j.full_vocab
                                ? j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp)
                                : j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                             topk_ids.data() + (size_t)row * 64, 64, sp);
                            bonus = target;
                            match = (target == candidate);
                        } else if (j.full_vocab) {
                            int target = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                            bonus = target;
                            match = (target == candidate);
                        } else {
                            match = j.sampler.verify_draft_token_dist_topk(
                                topk_vals.data() + (size_t)row * 64, topk_ids.data() + (size_t)row * 64, 64,
                                candidate, draft.q_ids[accepted].data(), draft.q_probs[accepted].data(),
                                (int)draft.q_ids[accepted].size(), sp, bonus);
                        }
                        if (!match) break;
                    }
                    if (accepted == draft.k) {
                        const int row = draft.row + accepted;
                        if (j.thinking_budget.must_force_close()) {
                            bonus = j.thinking_budget.forced_close_token();
                        } else if (!do_sample) {
                            bonus = next[row];
                        } else if (j.full_vocab) {
                            bonus = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                        } else {
                            bonus = j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                              topk_ids.data() + (size_t)row * 64, 64, sp);
                        }
                    }
                }
            } catch (...) {
                finished[i] = true;
                errors[i] = std::current_exception();
                continue;
            }

            if (!j.req.structured) j.thinking_budget.apply_verify(tokens.data() + draft.row + 1, accepted, bonus);
            auto& live = slot_live_[j.slot_id];
            const int n_commit = 1 + accepted;
            engine_.select_slot(j.slot_id);
            // Queue every slot's commit and wait once, at the drain before the next GPU step (or in finish_job).
            engine_.commit_verify(tokens.data() + draft.row, j.cur_pos, n_commit, /*defer=*/true, draft.row);
            if (live.valid) live.tokens.insert(live.tokens.end(), tokens.data() + draft.row,
                                               tokens.data() + draft.row + n_commit);
            j.mtp_last_toks.clear();
            j.mtp_last_pos.clear();
            for (int d = 0; d < accepted; ++d) {
                j.mtp_last_toks.push_back(tokens[draft.row + 1 + d]);
                j.mtp_last_pos.push_back(j.cur_pos + d);
            }
            j.mtp_last_toks.push_back(bonus);
            j.mtp_last_pos.push_back(j.cur_pos + accepted);
            if (j.mtp_ready) j.mtp_primed = true;

            j.cur_pos += n_commit;
            j.cur_tok = bonus;
            j.spec_drafted += draft.k;
            j.spec_accepted += accepted;
            j.spec_batched_steps += shared_verify ? 1 : 0;
            if (draft.k > 0) j.spec_rounds += 1;
            for (int d = 0; d <= accepted; ++d) {
                const int token = d < accepted ? tokens[draft.row + d + 1] : bonus;
                j.record_generated_token();
                const bool eos = j.req.stop_on_eos && eos_ids_.count(token) > 0;
                const bool keep = !eos && j.enqueue_token(token);
                const bool length = j.completion_tokens >= j.req.max_tokens ||
                                    (d == accepted && j.cur_pos >= engine_.max_seq_);
                if (eos || !keep || length) {
                    if (d < accepted || (!keep && !eos)) live.invalidate();
                    j.finish_reason = !eos && length ? "length" : "stop";
                    finished[i] = true;
                    break;
                }
            }
        }
        for (int i = slots - 1; i >= 0; --i) {
            if (!finished[i]) continue;
            finish_job(active[indices[i]], free_slots, errors[i]);
            active.erase(active.begin() + indices[i]);
        }
        return true;
        }
    }

    void run_loop() {
        std::vector<int> free_slots;
        for (int s = max_slots_ - 1; s >= 0; --s) free_slots.push_back(s);
        std::vector<std::shared_ptr<Job>> active;
        // Hardware-MMU unified KV eviction hook: evict LRU idle slot's mapped pages before rejecting growth.
        struct EvictGuard {
            EngineT& eng;
            ~EvictGuard() { eng.set_kv_evict_callback({}); }
        } evict_guard{engine_};
        if (engine_.kv_unified()) {
            engine_.set_kv_evict_callback([&]() -> bool {
                int victim = -1;
                uint64_t best_tick = UINT64_MAX;
                for (int sid : free_slots) {
                    if (engine_.slot_mapped_kv_tokens(sid) <= 0) continue;
                    uint64_t tk = slot_live_[(size_t)sid].valid ? slot_live_[(size_t)sid].last_used_tick : 0;
                    if (tk < best_tick) { best_tick = tk; victim = sid; }
                }
                if (victim < 0) return false;
                size_t freed = engine_.reclaim_slot_kv(victim);
                slot_live_[(size_t)victim].invalidate();
                return freed > 0;
            });
        }
        std::vector<float> topk_vals(64 * (size_t)std::max(engine_.max_decode_batch_, 8));
        std::vector<int>   topk_idxs(64 * (size_t)std::max(engine_.max_decode_batch_, 8));
        std::vector<int>   pos_buf(std::max(prefill_chunk_, 16));
        std::vector<int>   slot_ids, tok_ids, cur_positions, next_toks;
        // Requests sampled with top_k 0 (disabled) or > 64 read full-vocab logits instead: the GPU
        // top-64 path would silently truncate them to 64 candidates (the serial path already branches).
        const int vocab_size = engine_.cfg_.vocab_size;
        std::vector<float> full_logits;
        size_t prefill_cursor = 0; // round-robin start among the prefilling jobs
        auto ensure_full_rows = [&](int rows) {
            if ((int)(full_logits.size() / (size_t)vocab_size) < rows) full_logits.assign((size_t)rows * (size_t)vocab_size, 0.0f);
        };

        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (active.empty()) {
                    const xe2::HostScope idle_phase(xe2::HostPhase::Idle);
                    cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
                    if (stop_ && pending_.empty()) break;
                }
                // Queued jobs whose client left while waiting must not take a slot.
                for (auto it = pending_.begin(); it != pending_.end();) {
                    if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                        (*it)->finish_reason = "stop";
                        (*it)->finish_with_stats(GenerateStats{});
                        it = pending_.erase(it);
                    } else {
                        ++it;
                    }
                }
                while (!pending_.empty() && !free_slots.empty()) {
                    // Priority admission: admit short prompts (<= 4096 tok) ahead of long queued prompts
                    // unless the oldest queued request has waited > 2.0 s (anti-starvation).
                    size_t pick_idx = 0;
                    if (pending_.size() > 1) {
                        const auto now_adm = std::chrono::steady_clock::now();
                        const double head_wait_ms = std::chrono::duration<double, std::milli>(now_adm - pending_[0]->t_enqueued).count();
                        if (head_wait_ms < 2000.0 && pending_[0]->req.prompt_ids.size() > 4096) {
                            for (size_t pi = 1; pi < pending_.size(); ++pi) {
                                if (pending_[pi]->req.prompt_ids.size() <= 4096) { pick_idx = pi; break; }
                            }
                        }
                    }
                    // Unified KV admission, chunk-exact (src/kv_pool_admission.hpp): the job is admitted only
                    // when its prompt + max_tokens fits next to what every running job may still grow to, so
                    // no admitted job can meet an exhausted pool. Idle slots' pages count as free (they are
                    // evicted on demand). A job that fits only after others finish waits here, in order.
                    std::vector<xe2::KvSlotTarget> kv_active;
                    int kv_need_tokens = 0;
                    if (engine_.kv_unified()) {
                        kv_active = kv_active_targets(active);
                        kv_need_tokens = kv_pool_job_headroom_tokens(*pending_[pick_idx], engine_.max_seq_);
                        // A reset slot is the least any slot can cost this job.
                        const xe2::KvAdmitVerdict v =
                            engine_.kv_pool_admit(kv_active, {free_slots.back(), kv_need_tokens, /*fresh=*/true});
                        if (v.kind == xe2::KvAdmit::Never) {
                            auto job = pending_[pick_idx];
                            pending_.erase(pending_.begin() + (ptrdiff_t)pick_idx);
                            const std::string msg = xe2::kv_admit_message(v, kv_need_tokens, engine_.kv_pool_capacity_tokens(),
                                                                          engine_.kv_pool_chunk_bytes()) +
                                                    "; reduce the prompt or max_tokens, use --kv-quant int8 or int4, "
                                                    "reduce --max-concurrent, or increase --kv-pool-mb";
                            std::fprintf(stderr, "[KV-POOL] admission rejected: %s\n", msg.c_str());
                            job->finish_with_error(std::make_exception_ptr(std::runtime_error(msg)));
                            continue;
                        }
                        if (v.kind == xe2::KvAdmit::Wait) break;
                    }
                    auto job = pending_[pick_idx];
                    pending_.erase(pending_.begin() + (ptrdiff_t)pick_idx);
                    const bool spec_ok = xe2::structured_spec_allowed(job->req.structured.get());
                    const bool want_mtp = (!drafters_[0] && spec_ok && !job->req.sampling.reports_logprobs() &&
                                           mtp_k_ > 0 && engine_.cfg_.has_mtp);
                    const auto& sampling = job->req.sampling;
                    // Every non-logprobs request (including explicit top_k=0 or top_k>64) stays on DFlash-2:
                    // uses_gpu_topk() uses the fast GPU top-64 path; full_vocab uses exact full-vocab Leviathan
                    // rejection sampling (verify_draft_token_dist) with zero distribution distortion.
                    const bool want_dflash = drafters_[0] && spec_ok && !sampling.reports_logprobs();
                    if (want_dflash && !job->req.structured && sampling.temperature > 0.0f &&
                        !sampling.has_penalties() && !sampling.uses_gpu_topk()) {
                        std::fprintf(stderr,
                            "[dflash] note: sampled HTTP request has top_k=%d (outside GPU top-64 fast path); "
                            "verifying via exact full-vocab Leviathan rejection sampling (pass top_k in 1..64 for fast GPU top-k)\n",
                            sampling.top_k);
                    }
                    const bool pc_on = prefix_cache_ && prefix_cache_->enabled();
                    try {
                        job->vision = Qwen4PromptVision(vision_encoder_, job->req.prompt_ids, job->req.images);
                    } catch (...) {
                        job->finish_with_error(std::current_exception());
                        continue;
                    }

                    int best_live_idx = -1;
                    int best_live_len = 0;
                    if (pc_on) {
                        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
                            int sid = free_slots[fi];
                            int mlen = slot_live_[(size_t)sid].match_strict_prefix(
                                job->req.prompt_ids, want_mtp, want_dflash, job->vision.keys, engine_.gdn_state_dtype());
                            if (mlen > best_live_len) {
                                best_live_len = mlen;
                                best_live_idx = (int)fi;
                            }
                        }
                    }

                    std::shared_ptr<const xe2::Q4PrefixEntry> snap;
                    int snap_len = 0;
                    if (pc_on) {
                        snap = prefix_cache_->find_best(job->req.prompt_ids, want_mtp, want_dflash,
                                                        xe2::q4_request_split(job->req.prompt_ids, job->req.system_prefix_tokens),
                                                        job->vision.keys, engine_.gdn_state_dtype());
                        if (snap) snap_len = (int)snap->tokens.size();
                    }

                    int chosen_fi = (int)free_slots.size() - 1;
                    bool use_live = (best_live_idx >= 0 && best_live_len >= snap_len && best_live_len > 0);
                    // A live slot keeps the pages of its longest past request. When those do not fit next to
                    // the running jobs, reset the slot instead (the reset slot was checked above).
                    if (use_live && engine_.kv_unified() &&
                        engine_.kv_pool_admit(kv_active, {free_slots[(size_t)best_live_idx], kv_need_tokens, /*fresh=*/false}).kind !=
                            xe2::KvAdmit::Fits) {
                        use_live = false;
                    }
                    if (use_live) {
                        chosen_fi = best_live_idx;
                    } else if (active.empty() && !pc_on) {
                        auto it0 = std::find(free_slots.begin(), free_slots.end(), 0);
                        if (it0 != free_slots.end()) chosen_fi = (int)(it0 - free_slots.begin());
                    } else if (pc_on) {
                        uint64_t best_tick = UINT64_MAX;
                        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
                            int sid = free_slots[fi];
                            uint64_t tk = slot_live_[(size_t)sid].valid ? slot_live_[(size_t)sid].last_used_tick : 0;
                            if (tk < best_tick) { best_tick = tk; chosen_fi = (int)fi; }
                        }
                    }
                    std::swap(free_slots[(size_t)chosen_fi], free_slots.back());
                    job->slot_id = free_slots.back();
                    free_slots.pop_back();
                    if (want_dflash) job->dflash = (job->slot_id >= 0 && job->slot_id < (int)drafters_.size()) ? drafters_[job->slot_id] : nullptr;
                    job->t_start = std::chrono::steady_clock::now();
                    try {
                        engine_.drain_deferred();
                        if (use_live) {
                            engine_.select_slot(job->slot_id);
                            job->prefill_pos = best_live_len;
                            job->cached_tokens = best_live_len;
                            job->prefix_result = PrefixCacheResult::Live;
                            prefix_cache_->hits_live += 1;
                            prefix_cache_->saved_tokens += (uint64_t)best_live_len;
                        } else if (snap && snap_len > 0) {
                            engine_.select_slot(job->slot_id);
                            // Drop the slot's old pages: admission counted this job from a reset slot.
                            if (engine_.kv_unified()) engine_.reclaim_slot_kv(job->slot_id);
                            engine_.restore_prefix_entry(*snap);
                            job->prefill_pos = snap_len;
                            job->cached_tokens = snap_len;
                            job->prefix_result = PrefixCacheResult::Snapshot;
                            prefix_cache_->hits_snap += 1;
                            prefix_cache_->saved_tokens += (uint64_t)snap_len;
                        } else {
                            engine_.reset_slot(job->slot_id);
                            job->prefill_pos = 0;
                            job->cached_tokens = 0;
                            if (pc_on) {
                                job->prefix_result = PrefixCacheResult::Miss;
                                prefix_cache_->misses += 1;
                                prefix_cache_->diagnose_miss(
                                    job->req.prompt_ids, want_mtp, want_dflash,
                                    xe2::q4_request_split(job->req.prompt_ids, job->req.system_prefix_tokens),
                                    job->vision.keys, job->cache_miss_pos, job->cache_miss_reason, engine_.gdn_state_dtype());
                            }
                        }
                        if (auto* df = job->dflash) {
                            if (!use_live) {
                                if (snap && snap_len > 0) df->restore_kv_snapshot(snap->df_k_cache, snap->df_v_cache);
                                else df->reset_state();
                            }
                            job->df_ingest = xe2::Q4DFlashIngestTracker::from_cached(
                                job->cached_tokens, df->cfg().sliding_window);
                            const int observed = use_live ? job->cached_tokens : 0;
                            df->observe_tokens(job->req.prompt_ids.data() + observed,
                                               (int)job->req.prompt_ids.size() - observed);
                        }
                        slot_live_[(size_t)job->slot_id].invalidate();
                        job->vision.encode_suffix(job->cached_tokens);
                        engine_.set_vision_context(job->vision.context);
                    } catch (...) {
                        const std::exception_ptr ep = std::current_exception();
                        if (const auto ex = kv_pool_exhausted_of(ep)) {
                            kv_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
                            std::fprintf(stderr, "[KV-POOL] exhaustion at admission: %s\n", ex->what());
                        }
                        finish_job(job, free_slots, ep);
                        continue;
                    }
                    if (job->req.on_start) job->req.on_start();
                    job->mtp_ready = want_mtp;
                    job->tier2 = xe2::Tier2CheckpointPlan::make(
                        pc_on ? prefix_cache_ : nullptr, (int)job->req.prompt_ids.size(), job->cached_tokens,
                        job->req.system_prefix_tokens,
                        [this, &job, pc_on](int len) {
                            if (!pc_on || len <= 0) return false;
                            const size_t draft_bytes = job->dflash ? job->dflash->kv_snapshot_bytes(len) : 0;
                            return engine_.prefix_snapshot_bytes(len, job->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                        });
                    active.push_back(job);
                }
            }
            try {

            // 1. Progress one prefill chunk, taken in turn.
            //    by the prefilling jobs. Advancing only the lowest-index one let a long prompt starve
            //    every later request's prefill until it had completely finished.
            //    While slots are decoding, --decode-steps-per-prefill N lets N decode steps run between two
            //    prefill chunks (src/qwen4_interleave_policy.hpp); N = 1 keeps one chunk per decode step.
            bool has_decoding = false, has_prefilling = false;
            for (auto& j : active) (j->prefilling ? has_prefilling : has_decoding) = true;
            std::vector<int> mtp_tok_buf(std::max(prefill_chunk_, 16));
            const bool run_prefill = interleave_.prefill_now(has_prefilling, has_decoding);
            if (run_prefill) interleave_.on_prefill(has_decoding);

            // Priority prefill preemption: if a short prompt (<= 4096 remaining tokens) shares the
            // GPU with a long prefill (> 16384 remaining), advance the short prompt first for < 1 s SLA.
            size_t priority_prefill_idx = active.size();
            if (run_prefill && active.size() > 1) {
                bool has_long_pre = false;
                size_t best_short = active.size();
                int best_rem = 4097;
                for (size_t idx = 0; idx < active.size(); ++idx) {
                    if (!active[idx]->prefilling) continue;
                    const int rem = (int)active[idx]->req.prompt_ids.size() - active[idx]->prefill_pos;
                    if (rem > 16384) has_long_pre = true;
                    if (rem > 0 && rem <= 4096 && rem < best_rem) { best_rem = rem; best_short = idx; }
                }
                if (has_long_pre && best_short < active.size()) priority_prefill_idx = best_short;
            }

            // One pass from the cursor: the first prefilling job found takes this chunk (or resumes its
            // paused layer slice when --prefill-layer-slice > 0, yielding between slices so decoding slots
            // never stall behind a full 40-layer chunk).
            for (size_t scan = 0; run_prefill && scan < active.size(); ++scan) {
                size_t i = active.size();
                if (active_slice_.in_flight()) {
                    for (size_t k = 0; k < active.size(); ++k) {
                        if (active[k] == sliced_job_) { i = k; break; }
                    }
                    if (i == active.size()) {
                        active_slice_.abort();
                        sliced_job_.reset();
                        engine_.abort_prefill_layer_slice();
                        break;
                    }
                } else {
                    i = (priority_prefill_idx < active.size() && scan == 0)
                        ? priority_prefill_idx
                        : ((prefill_cursor + scan) % active.size());
                }
                auto& j = active[i];
                if (!j->prefilling) {
                    if (active_slice_.in_flight()) {
                        active_slice_.abort();
                        sliced_job_.reset();
                        engine_.abort_prefill_layer_slice();
                        break;
                    }
                    continue;
                }
                if (!active_slice_.in_flight() && priority_prefill_idx == active.size()) {
                    prefill_cursor = (i + 1) % active.size();
                }
                if (j->cancelled.load(std::memory_order_relaxed)) {
                    j->finish_reason = "stop";
                    finish_job(j, free_slots);
                    active.erase(active.begin() + i);
                    break;
                }
                engine_.drain_deferred();
                engine_.select_slot(j->slot_id);
                if (j->vision.context.active()) engine_.set_vision_context(j->vision.context);
                int n_prompt = (int)j->req.prompt_ids.size();
                const xe2::Q4PrefillCheckpoint checkpoint(
                    j->tier2.system_len == 0 ? prefix_cache_ : nullptr,
                    j->req.prompt_ids, j->cached_tokens, j->vision.keys);
                int eff_chunk = 0;
                int ch = 0;
                bool is_last = false;
                int out_tok = 0;
                if (prefill_layer_slice_ > 0) {
                    if (!active_slice_.in_flight()) {
                        // Keep DFlash prefill chunking stable across C=1 and C=2.
                        eff_chunk = has_decoding && !j->dflash ? std::min(prefill_chunk_, 512) : prefill_chunk_;
                        ch = (j->tier2.system_len > 0)
                            ? j->tier2.clamp_chunk_end(j->prefill_pos, std::min(eff_chunk, n_prompt - j->prefill_pos))
                            : checkpoint.chunk_size(j->prefill_pos, eff_chunk);
                        if (prefix_cache_ && prefix_cache_->enabled()) {
                            ch = xe2::q4_vision_chunk_tokens(
                                j->prefill_pos, ch, eff_chunk, j->vision.keys, j->mtp_ready, j->tier2,
                                [&](int len) {
                                    const size_t draft_bytes = j->dflash ? j->dflash->kv_snapshot_bytes(len) : 0;
                                    return engine_.prefix_snapshot_bytes(len, j->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                                });
                        }
                        is_last = (j->prefill_pos + ch == n_prompt);
                        active_slice_.begin_chunk(j->slot_id, j->prefill_pos, j->prefill_pos + ch,
                                                  engine_.cfg_.num_layers, prefill_layer_slice_, is_last,
                                                  engine_.cfg_.ple_layer_idx);
                        sliced_job_ = j;
                        sliced_eff_chunk_ = eff_chunk;
                        sliced_is_last_ = is_last;
                    } else {
                        eff_chunk = sliced_eff_chunk_;
                        ch = active_slice_.token_end - active_slice_.token_begin;
                        is_last = sliced_is_last_;
                    }
                    const xe2::LayerSlicePlan plan = active_slice_.next_slice();
                    for (int k = 0; k < ch; ++k) pos_buf[k] = plan.token_begin + k;
                    const bool want_lm = plan.is_last_slice && is_last;
                    engine_.prefill_chunk_layer_slice(&j->req.prompt_ids[plan.token_begin], pos_buf.data(), ch,
                                                      plan.layer_begin, plan.layer_end,
                                                      want_lm ? &out_tok : nullptr, want_lm, nullptr, true);
                    active_slice_.complete_slice(plan);
                    if (!plan.is_last_slice) {
                        // Yield to decoding slots after this layer slice (~3.5 ms/layer) for <= 15 ms p99 TBT.
                        break;
                    }
                    sliced_job_.reset();
                } else {
                    // Keep DFlash prefill chunking stable across C=1 and C=2. Changing QSA
                    // prefill shapes when the other slot starts decoding can change vision logits.
                    eff_chunk = has_decoding && !j->dflash ? std::min(prefill_chunk_, 512) : prefill_chunk_;
                    ch = (j->tier2.system_len > 0)
                        ? j->tier2.clamp_chunk_end(j->prefill_pos, std::min(eff_chunk, n_prompt - j->prefill_pos))
                        : checkpoint.chunk_size(j->prefill_pos, eff_chunk);
                    if (prefix_cache_ && prefix_cache_->enabled()) {
                        ch = xe2::q4_vision_chunk_tokens(
                            j->prefill_pos, ch, eff_chunk, j->vision.keys, j->mtp_ready, j->tier2,
                            [&](int len) {
                                const size_t draft_bytes = j->dflash ? j->dflash->kv_snapshot_bytes(len) : 0;
                                return engine_.prefix_snapshot_bytes(len, j->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                            });
                    }
                    is_last = (j->prefill_pos + ch == n_prompt);
                    for (int k = 0; k < ch; ++k) pos_buf[k] = j->prefill_pos + k;
                    engine_.forward_batch(&j->req.prompt_ids[j->prefill_pos], pos_buf.data(), ch,
                                          is_last ? &out_tok : nullptr, is_last, nullptr, false);
                }
                if (auto* df = j->dflash) {
                    const int end = j->prefill_pos + ch;
                    const bool df_cache = prefix_cache_ && prefix_cache_->enabled();
                    int first = 0, last = 0;
                    if (xe2::Q4DFlashIngestTracker::chunk_span(
                            j->prefill_pos, end, j->tier2, n_prompt,
                            df->cfg().sliding_window, prefill_chunk_, df_cache, first, last)) {
                        df->ingest_context(first, last - first, first - j->prefill_pos);
                        j->df_ingest.record_ingest(first, last);
                    }
                    if (is_last || j->df_ingest.ring_complete(end, df->cfg().sliding_window))
                        checkpoint.save_dflash(end, engine_, *df);
                }
                if (is_last) {
                    auto t1 = std::chrono::steady_clock::now();
                    j->prefill_ms = std::chrono::duration<double, std::milli>(t1 - j->t_start).count();
                    j->t_dec0 = t1;
                    int first_tok = out_tok;
                    if (j->thinking_budget.must_force_close()) {
                        first_tok = j->thinking_budget.apply_step(first_tok);
                        if (j->req.structured) j->req.structured->accept(first_tok);
                    } else if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            try {
                                first_tok = xe2::sample_structured_target(j->sampler, full_logits.data(), vocab_size,
                                                      j->req.sampling, j->req.structured.get(), eos_ids_);
                            } catch (...) {
                                finish_job(j, free_slots, std::current_exception());
                                active.erase(active.begin() + i);
                                break;
                            }
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            first_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (!j->thinking_budget.forced()) j->thinking_budget.on_token(first_tok);
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch - 1; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        mtp_tok_buf[ch - 1] = first_tok;
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    j->prefill_pos += ch;
                    j->cur_tok = first_tok;
                    j->cur_pos = n_prompt;
                    j->prefilling = false;
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(first_tok) > 0);
                    bool keep = !eos && j->enqueue_token(first_tok);
                    if (prefix_cache_ && prefix_cache_->enabled()) {
                        auto& sl = slot_live_[(size_t)j->slot_id];
                        sl.tokens = j->req.prompt_ids;
                        sl.images = j->vision.keys;
                        sl.has_mtp = j->mtp_ready;
                        sl.has_dflash = j->dflash != nullptr;
                        sl.gdn_state_dtype = engine_.gdn_state_dtype();
                        sl.valid = true;
                        sl.last_used_tick = ++slot_tick_;
                        if (j->dflash) {
                            if (j->tier2.system_len > 0 && j->tier2.keep_end_entry(n_prompt) &&
                                prefix_cache_->should_save(n_prompt, j->cached_tokens))
                                save_dflash_snapshot(*j, n_prompt);
                        } else if (j->tier2.system_len > 0) {
                            if (prefix_cache_ && prefix_cache_->should_save(n_prompt, j->cached_tokens) && j->tier2.keep_end_entry(n_prompt) &&
                                engine_.prefix_snapshot_bytes(n_prompt, j->mtp_ready) <= prefix_cache_->max_bytes()) {
                                try {
                                    engine_.enqueue_async_prefix_entry(*prefix_cache_, j->req.prompt_ids, j->mtp_ready,
                                                                       j->tier2.split_len_for(n_prompt), j->vision.keys);
                                } catch (...) {}
                            }
                        } else {
                            checkpoint.save(n_prompt, engine_, j->mtp_ready);
                        }
                    }
                    const bool length = j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_;
                    if (eos || !keep || length) {
                        // Match single-slot DFlash if its first token is EOS at the limit.
                        j->finish_reason = length && !(j->dflash && eos) ? "length" : "stop";
                        finish_job(j, free_slots);
                        active.erase(active.begin() + i);
                        break;
                    }
                } else {
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    const int end = j->prefill_pos + ch;
                    if (prefix_cache_) {
                        if (j->dflash) {
                            const int take = j->tier2.checkpoint_len(end, eff_chunk);
                            if (take > 0 && j->df_ingest.ring_complete(take, j->dflash->cfg().sliding_window))
                                save_dflash_snapshot(*j, take);
                        } else {
                            put_qwen4_midprompt_snapshot(*prefix_cache_, engine_, j->tier2, j->req.prompt_ids,
                                                         end, eff_chunk, j->mtp_ready, j->vision.keys);
                        }
                    }
                    j->prefill_pos = end;
                    if (!j->dflash) checkpoint.save(end, engine_, j->mtp_ready);
                }
                break; // Interleave 1 prefill chunk per decode step so active users get smooth SSE latency!
            }

            // 2. Collect all decoding slots and run ONE batched multi-slot decode step (or C=1 MTP!)
            slot_ids.clear(); tok_ids.clear(); cur_positions.clear();
            std::vector<size_t> dec_indices;
            for (size_t i = 0; i < active.size(); ++i) {
                if (!active[i]->prefilling) {
                    dec_indices.push_back(i);
                    slot_ids.push_back(active[i]->slot_id);
                    tok_ids.push_back(active[i]->cur_tok);
                    cur_positions.push_back(active[i]->cur_pos);
                }
            }
            if (dec_indices.empty()) continue;
            interleave_.on_decode();

            int M = (int)dec_indices.size();
            // Agentic Turbo jump-forward (opt-in via XE_STRUCTURED_SPEC=1): batch-feed grammar-forced runs
            // (p = 1.0, not EOS, outside reasoning, no logprobs) in exact M <= 8 chunks.
            {
                bool any_forced = false;
                std::vector<std::pair<size_t, std::exception_ptr>> forced_done;
                for (size_t idx : dec_indices) {
                    auto& j = active[idx];
                    if (!xe2::agentic_turbo_enabled(j->req.structured.get())) continue;
                    const int remaining = j->req.max_tokens - j->completion_tokens;
                    if (remaining <= 0 || j->cur_pos >= engine_.max_seq_) continue;
                    ensure_full_rows(1);
                    xe2::ForcedRunStep step;
                    try {
                        step = xe2::step_forced_run(
                            j->cur_tok, j->cur_pos, remaining, engine_.max_seq_,
                            j->sampler, j->req.sampling, j->req.structured.get(), eos_ids_,
                            &j->thinking_budget, full_logits.data(), vocab_size,
                            [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                                engine_.drain_deferred();
                                engine_.select_slot(j->slot_id);
                                if constexpr (!std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                                    if (j->mtp_ready && !j->mtp_last_toks.empty()) {
                                        engine_.copy_slot_mtp_h(j->slot_id, (int)j->mtp_last_toks.size());
                                        engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                                            (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                                        j->mtp_last_toks.clear();
                                        j->mtp_last_pos.clear();
                                    }
                                }
                                if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                                    engine_.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/false);
                                } else {
                                    if (fm == 1) {
                                        engine_.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                                    } else {
                                        engine_.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                                        engine_.commit_verify(f_toks, f_pos[0], fm, /*defer=*/false);
                                    }
                                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                                        if (j->dflash) j->dflash->ingest_context(f_pos[0], fm, 0, /*defer=*/false);
                                    }
                                }
                            },
                            std::min(xe2::kAgenticTurboMaxBatch, engine_.max_decode_batch_));
                    } catch (...) {
                        any_forced = true;
                        forced_done.emplace_back(idx, std::current_exception());
                        continue;
                    }
                    if (!step.active()) continue;
                    any_forced = true;
                    auto& live = slot_live_[(size_t)j->slot_id];
                    if (live.valid) {
                        live.tokens.insert(live.tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                    }
                    if (j->mtp_ready) {
                        j->mtp_primed = true;
                        j->mtp_last_toks = step.emitted_tokens;
                        j->mtp_last_pos = step.input_positions;
                    }
                    j->cur_pos += step.batch_size();
                    j->cur_tok = step.next_token();
                    j->spec_drafted += step.forced_count;
                    j->spec_accepted += step.forced_count;
                    const int n_emit = (int)step.emitted_tokens.size();
                    for (int d = 0; d < n_emit; ++d) {
                        const int tok = step.emitted_tokens[(size_t)d];
                        j->record_generated_token();
                        const bool eos = j->req.stop_on_eos && eos_ids_.count(tok) > 0;
                        const bool keep = !eos && j->enqueue_token(tok);
                        const bool length = j->completion_tokens >= j->req.max_tokens ||
                                            (d + 1 == n_emit && j->cur_pos >= engine_.max_seq_);
                        if (eos || !keep || length) {
                            if (d + 1 < n_emit || (!keep && !eos)) live.invalidate();
                            j->finish_reason = !eos && length ? "length" : "stop";
                            forced_done.emplace_back(idx, std::exception_ptr{});
                            break;
                        }
                    }
                }
                if (any_forced) {
                    for (int k = (int)forced_done.size() - 1; k >= 0; --k) {
                        const auto& [idx, error] = forced_done[(size_t)k];
                        finish_job(active[idx], free_slots, error);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                    }
                    continue;
                }
            }
            if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                if (drafters_[0] && run_dflash_round(active, dec_indices, free_slots)) continue;
            }
            engine_.drain_deferred();
            // Wave 3B: Single-user HTTP server gets FULL built-in MTP (--mtp-k) speed!
            if (M == 1 && active.size() == 1 && active[0]->mtp_ready && mtp_k_ > 0) {
                auto& j = active[0];
                engine_.select_slot(j->slot_id);
                const bool do_sample = j->req.sampling.needs_cpu_selection();
                int remaining = j->req.max_tokens - j->completion_tokens;
                int k_want = std::min(mtp_k_, std::min(remaining - 1, engine_.max_seq_ - j->cur_pos - 2));
                if (!j->mtp_primed || k_want <= 0) {
                    int next_tok = 0;
                    engine_.forward_batch(&j->cur_tok, &j->cur_pos, 1, &next_tok, true, nullptr, false,
                                          /*compute_topk=*/do_sample && !j->full_vocab);
                    if (j->req.structured) {
                        ensure_full_rows(1);
                        engine_.read_all_logits(full_logits.data(), 1);
                        next_tok = xe2::verify_structured_draft_tokens(j->sampler, full_logits.data(), vocab_size, nullptr, 0,
                            j->req.sampling, *j->req.structured, eos_ids_, &j->thinking_budget).bonus;
                    } else if (do_sample) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            next_tok = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            next_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(j->cur_tok);
                    j->mtp_primed = true;
                    j->mtp_last_toks = {next_tok};
                    j->mtp_last_pos  = {j->cur_pos};
                    j->cur_tok = next_tok;
                    j->cur_pos += 1;
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(next_tok) > 0);
                    bool keep = !eos && j->enqueue_token(next_tok);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop";
                        finish_job(j, free_slots);
                        active.erase(active.begin());
                    }
                    continue;
                }
                // Full MTP draft + verify + commit step!
                std::vector<int> draft_toks(k_want);
                std::vector<std::vector<int>> q_ids(k_want);
                std::vector<std::vector<float>> q_probs(k_want);
                const bool sample_draft = do_sample && !j->req.sampling.has_penalties() && !j->req.structured;
                int d0_g = 0;
                engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                    (int)j->mtp_last_toks.size(), true, &d0_g, true, sample_draft);
                if (!sample_draft) {
                    draft_toks[0] = d0_g;
                } else if (j->full_vocab) {
                    // Draft from the shadow head's full logits; verification below is target-sample matching.
                    ensure_full_rows(1);
                    engine_.read_all_logits(full_logits.data(), 1);
                    draft_toks[0] = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                } else {
                    engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[0] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                      j->req.sampling, q_ids[0], q_probs[0]);
                }
                for (int d = 1; d < k_want; ++d) {
                    int dp = j->cur_pos + d - 1, dt = draft_toks[d - 1], dg = 0;
                    engine_.mtp_forward(&dt, &dp, 1, false, &dg, true, sample_draft);
                    if (!sample_draft) {
                        draft_toks[d] = dg;
                    } else if (j->full_vocab) {
                        engine_.read_all_logits(full_logits.data(), 1);
                        draft_toks[d] = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                    } else {
                        engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        draft_toks[d] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                          j->req.sampling, q_ids[d], q_probs[d]);
                    }
                }
                int M_ver = 1 + k_want;
                std::vector<int> v_toks(M_ver), v_pos(M_ver), v_next(M_ver);
                v_toks[0] = j->cur_tok; v_pos[0] = j->cur_pos;
                for (int d = 0; d < k_want; ++d) { v_toks[1 + d] = draft_toks[d]; v_pos[1 + d] = j->cur_pos + 1 + d; }
                engine_.forward_batch(v_toks.data(), v_pos.data(), M_ver, v_next.data(), true, nullptr, true,
                                      /*compute_topk=*/do_sample && !j->full_vocab);
                std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
                int n_acc = 0, bonus = 0;
                if (j->req.structured) {
                    ensure_full_rows(M_ver);
                    engine_.read_all_logits(full_logits.data(), M_ver);
                    const auto verdict = xe2::verify_structured_draft_tokens(j->sampler, full_logits.data(), vocab_size,
                        draft_toks.data(), k_want, j->req.sampling, *j->req.structured, eos_ids_, &j->thinking_budget);
                    n_acc = verdict.accepted;
                    bonus = verdict.bonus;
                } else if (!do_sample) {
                    for (int d = 0; d < k_want; ++d) { if (v_next[d] == draft_toks[d]) ++n_acc; else break; }
                    bonus = v_next[n_acc];
                } else if (j->full_vocab) {
                    // Exact target-sample matching against full-vocab rows (drafts carry no q distribution here).
                    ensure_full_rows(M_ver);
                    engine_.read_all_logits(full_logits.data(), M_ver);
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        int repl = 0;
                        if (j->sampler.verify_draft_token(full_logits.data() + (size_t)d * vocab_size, vocab_size, draft_toks[d],
                                                          j->req.sampling, repl)) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected) {
                        bonus = j->sampler.sample_one(full_logits.data() + (size_t)k_want * vocab_size, vocab_size, j->req.sampling);
                    }
                } else {
                    engine_.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        int repl = 0;
                        if (j->sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                                                                    topk_idxs.data() + (size_t)d * 64, 64,
                                                                    draft_toks[d], q_ids[d].data(), q_probs[d].data(),
                                                                    (int)q_ids[d].size(), j->req.sampling, repl)) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected) {
                        bonus = j->sampler.sample_from_topk(topk_vals.data() + (size_t)k_want * 64,
                                                            topk_idxs.data() + (size_t)k_want * 64, 64, j->req.sampling);
                    }
                }
                if (!j->req.structured) j->thinking_budget.apply_verify(draft_toks.data(), n_acc, bonus);
                accept_phase.reset();
                engine_.commit_verify(v_toks.data(), j->cur_pos, 1 + n_acc, /*defer=*/true);
                j->spec_drafted += k_want;
                j->spec_accepted += n_acc;
                if (k_want > 0) j->spec_rounds += 1;
                if (slot_live_[(size_t)j->slot_id].valid) {
                    auto& stoks = slot_live_[(size_t)j->slot_id].tokens;
                    for (int cc = 0; cc < 1 + n_acc; ++cc) stoks.push_back(v_toks[cc]);
                }
                j->mtp_last_toks.clear(); j->mtp_last_pos.clear();
                bool done_job = false;
                for (int d = 0; d < n_acc; ++d) {
                    int tk = draft_toks[d];
                    j->mtp_last_toks.push_back(tk); j->mtp_last_pos.push_back(j->cur_pos + d);
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(tk) > 0);
                    bool keep = !eos && j->enqueue_token(tk);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens) ? "length" : "stop";
                        done_job = true; break;
                    }
                }
                if (!done_job) {
                    j->mtp_last_toks.push_back(bonus); j->mtp_last_pos.push_back(j->cur_pos + n_acc);
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(bonus) > 0);
                    bool keep = !eos && j->enqueue_token(bonus);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos + 1 + n_acc >= engine_.max_seq_) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos + 1 + n_acc >= engine_.max_seq_)
                                               ? "length" : "stop";
                        done_job = true;
                    }
                }
                j->cur_tok = bonus;
                j->cur_pos += 1 + n_acc;
                if (done_job) {
                    finish_job(j, free_slots);
                    active.erase(active.begin());
                }
                continue;
            }

            if (!drafters_[0] && mtp_k_ > 0 && run_mtp_round(active, dec_indices, free_slots)) continue;

            // Non-MTP batched decode fallback (e.g. C=5..8): mark slots' MTP KV stale so we never read out-of-sync MTP state.
            for (size_t idx : dec_indices) {
                if (active[idx]->mtp_ready) {
                    active[idx]->mtp_ready = false;
                    slot_live_[(size_t)active[idx]->slot_id].has_mtp = false;
                }
            }

            next_toks.assign(M, 0);
            // The GPU top-64 is read only for rows that sample from it; greedy, logprobs, penalties and structured rows do not.
            bool need_topk = false;
            for (int m = 0; m < M; ++m) {
                const auto& jm = active[dec_indices[m]];
                need_topk |= jm->req.sampling.needs_cpu_selection() && !jm->full_vocab;
            }
            if (M == 1) {
                // Single active user fallback (serial recorded-graph M=1 step)
                engine_.select_slot(slot_ids[0]);
                engine_.forward_batch(&tok_ids[0], &cur_positions[0], 1, &next_toks[0], true, nullptr, false, need_topk);
            } else {
                // Multi-user continuous batching: ALL weights shared across M concurrent users!
                engine_.forward_slots_batch(slot_ids.data(), tok_ids.data(), cur_positions.data(), M, next_toks.data(), need_topk);
            }
            if (need_topk) engine_.read_topk_logits(M, 64, topk_vals.data(), topk_idxs.data());

            std::vector<std::pair<size_t, std::exception_ptr>> to_remove;
            for (int m = 0; m < M; ++m) {
                auto& j = active[dec_indices[m]];
                if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(tok_ids[m]);
                int tok = next_toks[m];
                const bool tb_forced_now = j->thinking_budget.must_force_close();
                if (tb_forced_now) {
                    tok = j->thinking_budget.apply_step(tok);
                    if (j->req.structured) j->req.structured->accept(tok);
                } else if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                    if (j->full_vocab) {
                        ensure_full_rows(1);
                        engine_.read_logits_row(m, full_logits.data());
                        try {
                            tok = xe2::sample_structured_target(j->sampler, full_logits.data(), vocab_size,
                                                j->req.sampling, j->req.structured.get(), eos_ids_);
                        } catch (...) {
                            to_remove.emplace_back(dec_indices[m], std::current_exception());
                            continue;
                        }
                    } else {
                        tok = j->sampler.sample_from_topk(topk_vals.data() + (size_t)m * 64,
                                                          topk_idxs.data() + (size_t)m * 64, 64, j->req.sampling);
                    }
                }
                if (!tb_forced_now) j->thinking_budget.on_token(tok);
                j->cur_tok = tok;
                j->cur_pos += 1;
                j->record_generated_token();
                bool eos = (j->req.stop_on_eos && eos_ids_.count(tok) > 0);
                bool keep = !eos && j->enqueue_token(tok);
                if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                    j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop";
                    to_remove.emplace_back(dec_indices[m], std::exception_ptr{});
                }
            }
            for (int k = (int)to_remove.size() - 1; k >= 0; --k) {
                const auto& [idx, error] = to_remove[k];
                finish_job(active[idx], free_slots, error);
                active.erase(active.begin() + idx);
            }
            } catch (...) {
                // P0-3: Fail closed cleanly on active jobs without crashing the server. Unified-pool pressure
                // isolates one victim first; every other exception still fails the whole batch turn closed.
                std::exception_ptr ep = std::current_exception();
                if (handle_kv_pool_exhaustion(active, free_slots, ep)) continue;
                active_slice_.abort();
                sliced_job_.reset();
                engine_.abort_prefill_layer_slice();
                if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                    try { engine_.drain_deferred(); } catch (...) {}
                }
                for (auto& aj : active) {
                    free_slots.push_back(aj->slot_id);
                    aj->finish_with_error(ep);
                }
                active.clear();
                for (int s : free_slots) {
                    if (s >= 0 && s < (int)slot_live_.size()) slot_live_[(size_t)s].invalidate();
                    try { engine_.reset_slot(s); } catch (...) {}
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Tier-2 mid-prompt checkpoints (qwen4_prefix_cache.hpp). The plan fixes the one chunk split they
// depend on and names the non-last chunk ends worth a snapshot; a capture is skipped when the budget
// can never hold it. A failed capture never fails the request: the end-of-prompt snapshot still applies.
template <typename EngineT>
static int run_qwen4_session(EngineT& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int mtp_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {},
                             xe2::Q4PrefixCache* prefix_cache = nullptr,
                             xe2::Q4LiveSlotState* live_state = nullptr,
                             Qwen4PromptVision* vision = nullptr,
                             int system_prefix_tokens = 0,
                             int prefill_layer_slice = 0) {
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) mtp_k = 0;
    const bool use_mtp_early = (mtp_k > 0 && engine.cfg_.has_mtp);
    const std::span<const xe2::Qwen4ImageKey> image_keys = vision ? std::span<const xe2::Qwen4ImageKey>(vision->keys)
                                                                 : std::span<const xe2::Qwen4ImageKey>{};
    const int n_prompt = (int)prompt.size();
    int cached_tokens = 0;
    const bool pc_on = (prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    if (pc_on) {
        int live_len = live_state ? live_state->match_strict_prefix(prompt, use_mtp_early, false, image_keys, engine.gdn_state_dtype()) : 0;
        auto snap = prefix_cache->find_best(prompt, use_mtp_early, false,
                                            xe2::q4_request_split(prompt, system_prefix_tokens), image_keys, engine.gdn_state_dtype());
        if (live_state) live_state->invalidate();
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
        } else if (snap && snap_len > 0) {
            engine.restore_prefix_entry(*snap);
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            if (io.stats) {
                io.stats->prefix_result = PrefixCacheResult::Miss;
                prefix_cache->diagnose_miss(prompt, use_mtp_early, false,
                                            xe2::q4_request_split(prompt, system_prefix_tokens),
                                            image_keys, io.stats->cache_miss_pos, io.stats->cache_miss_reason, engine.gdn_state_dtype());
            }
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
    }
    if (vision && vision->context.active()) {
        vision->encode_suffix(cached_tokens);
        engine.set_vision_context(vision->context);
    } else {
        engine.clear_vision_context();
    }
    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    // Forcing a chunk boundary regroups the GDN recurrence and changes the run, so the system split is
    // only forced when a snapshot of it would actually be stored; a request whose capture cannot fit
    // the budget runs unperturbed rather than paying for a boundary nothing will reuse.
    auto snapshot_fits = [&](int len) {
        if (!pc_on || len <= 0) return false;
        if (!xe2::q4_image_prefix_boundary(image_keys, len, use_mtp_early)) return false;
        return engine.prefix_snapshot_bytes(len, use_mtp_early) <= prefix_cache->max_bytes();
    };
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        pc_on ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens, snapshot_fits);
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    // top-p with no top_k on one GPU: the decode step reads the GPU top-64 + softmax mass instead of the full row.
    bool gpu_nucleus = false;
    if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
        gpu_nucleus = !io.structured && xe2::Sampler::nucleus_from_topk_ok(sp);
    }
    const bool use_mtp = (mtp_k > 0 && engine.cfg_.has_mtp);
    xe2::Sampler sampler(sp, prompt);

    xe2::host_profile_reset();
    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + std::max(mtp_k, 1)) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + std::max(mtp_k, 1)) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + std::max(mtp_k, 1)) * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> mtp_tok_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((pc_on && plan.system_len == 0) ? prefix_cache : nullptr, prompt, cached_tokens, image_keys);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        if (prefill_layer_slice == 0 && engine.can_layer_major_prefill() && !(vision && vision->context.active()) && !pc_on) {
            const int lm_n = use_mtp ? (n_prompt - pos - 1) : (n_prompt - pos);
            const bool lm_want_lm = !use_mtp;
            const bool want_full_logits = lm_want_lm && (!dump_logits_path.empty() || (do_sample && !use_gpu_topk));
            int lm_out_tok = 0;
            const int lm_done = (lm_n > 0)
                ? engine.forward_prefill_layer_major(&prompt[pos], pos, lm_n, prefill_chunk,
                                                     lm_want_lm ? &lm_out_tok : nullptr,
                                                     /*compute_lm_head=*/lm_want_lm,
                                                     want_full_logits ? logits_host.data() : nullptr,
                                                     /*compute_topk=*/lm_want_lm && use_gpu_topk,
                                                     io.abort_probe, /*feed_mtp=*/use_mtp)
                : 0;
            if (lm_done > 0) pos += lm_done;
            if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
            if (lm_done > 0) {
                if (pos < n_prompt) continue;
                if (!dump_logits_path.empty()) {
                    std::ofstream ofs(dump_logits_path, std::ios::binary);
                    ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
                }
                if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                    first_tok = io.thinking_budget->apply_step(lm_out_tok);
                    if (io.structured) io.structured->accept(first_tok);
                } else {
                    if (!do_sample) {
                        first_tok = lm_out_tok;
                    } else if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                    } else {
                        first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    }
                    if (io.thinking_budget) io.thinking_budget->on_token(first_tok);
                }
                break;
            }
        }
        int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        if (pc_on) chunk = xe2::q4_vision_chunk_tokens(pos, chunk, prefill_chunk, image_keys, use_mtp, plan, snapshot_fits);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        if (!is_last && prefill_layer_slice == 0) {
            const int next_pos = pos + chunk;
            int next_chunk = (plan.system_len > 0)
                ? plan.clamp_chunk_end(next_pos, std::min(prefill_chunk, n_prompt - next_pos))
                : checkpoint.chunk_size(next_pos, prefill_chunk);
            if (pc_on) next_chunk = xe2::q4_vision_chunk_tokens(next_pos, next_chunk, prefill_chunk, image_keys, use_mtp, plan, snapshot_fits);
            if (next_chunk > 16) engine.set_next_prefill_hint(prompt.data(), n_prompt, next_pos, next_chunk);
        }
        int out_tok = 0;
        bool need_full_logits = is_last && (!dump_logits_path.empty() || (do_sample && !use_gpu_topk));
        if (prefill_layer_slice > 0) {
            xe2::PrefillSliceState sl;
            sl.begin_chunk(0, pos, pos + chunk, engine.cfg_.num_layers, prefill_layer_slice, is_last,
                           engine.cfg_.ple_layer_idx);
            while (sl.in_flight()) {
                const xe2::LayerSlicePlan sp_slice = sl.next_slice();
                const bool want_lm = sp_slice.is_last_slice && is_last;
                engine.prefill_chunk_layer_slice(&prompt[pos], positions_buf.data(), chunk,
                                                 sp_slice.layer_begin, sp_slice.layer_end,
                                                 want_lm ? &out_tok : nullptr, want_lm,
                                                 (want_lm && need_full_logits) ? logits_host.data() : nullptr,
                                                 /*compute_topk=*/use_gpu_topk);
                sl.complete_slice(sp_slice);
            }
        } else {
            engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                                 is_last ? &out_tok : nullptr,
                                 /*compute_lm_head=*/is_last,
                                 need_full_logits ? logits_host.data() : nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
        }
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                first_tok = io.thinking_budget->apply_step(out_tok);
                if (io.structured) io.structured->accept(first_tok);
            } else {
                if (!do_sample) {
                    first_tok = out_tok;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                } else {
                    first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                }
                if (io.thinking_budget) io.thinking_budget->on_token(first_tok);
            }
            if (use_mtp) {
                for (int i = 0; i < chunk - 1; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
                mtp_tok_buf[chunk - 1] = first_tok;
                engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                                   /*from_target_h=*/true, nullptr,
                                   /*compute_lm_head=*/false, /*compute_topk=*/false);
            }
        } else if (use_mtp) {
            for (int i = 0; i < chunk; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
            engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                               /*from_target_h=*/true, nullptr,
                               /*compute_lm_head=*/false, /*compute_topk=*/false);
        }
        if (!is_last && pc_on) {
            put_qwen4_midprompt_snapshot(*prefix_cache, engine, plan, prompt, pos + chunk, prefill_chunk, use_mtp, image_keys);
        }
        pos += chunk;
        checkpoint.save(pos, engine, use_mtp);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int mtp_reached[8] = {0}, mtp_acc_d[8] = {0};
    int nucleus_fallbacks = 0;  // GPU top-64 steps whose top-p nucleus needed the full logits
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));
    if (live_state && pc_on) {
        live_state->tokens = prompt;
        live_state->images.assign(image_keys.begin(), image_keys.end());
        live_state->has_mtp = use_mtp;
        live_state->has_dflash = false;
        live_state->gdn_state_dtype = engine.gdn_state_dtype();
        live_state->valid = true;
    }
    if (pc_on && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, use_mtp) <= prefix_cache->max_bytes()) {
        try {
            std::vector<xe2::Qwen4ImageKey> imgs(image_keys.begin(), image_keys.end());
            engine.enqueue_async_prefix_entry(*prefix_cache, prompt, use_mtp, plan.split_len_for(n_prompt), std::move(imgs));
        } catch (...) {}
    }

    // For MTP step 0 right after prefill: we already fed prompt[n_prompt-1] + first_tok into MTP
    // above, and saved d_mtp_h_! Actually to predict draft[0] for pos=n_prompt from prefill's
    // target_h[n_prompt-1], we simply run lm_head or re-run 1-token MTP on the first decode step.
    // Simpler & exact: during decode loop, whenever we have accepted (1 + n_acc) tokens at
    // [prev_pos .. prev_pos + n_acc], we feed them to MTP on the next draft step.
    // Right after prefill, d_mtp_h_ holds the MTP post-layer hidden at (n_prompt - 1)!
    bool have_prefill_mtp_h = use_mtp;
    std::vector<int> last_accepted_toks;
    std::vector<int> last_accepted_pos;

    xe2::host_profile_reset();
    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        if (xe2::agentic_turbo_enabled(io.structured)) {
            const auto step = xe2::step_forced_run(
                cur_tok, pos, remaining, engine.max_seq_,
                sampler, sp, io.structured, eos_ids, io.thinking_budget.get(),
                logits_host.data(), vocab_size,
                [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                    if (use_mtp && !last_accepted_toks.empty()) {
                        engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                                           (int)last_accepted_toks.size(), /*from_target_h=*/true,
                                           nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
                        last_accepted_toks.clear();
                        last_accepted_pos.clear();
                    }
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/false);
                    } else if (fm == 1) {
                        engine.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                    } else {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                        engine.commit_verify(f_toks, f_pos[0], fm, /*defer=*/use_mtp);
                    }
                },
                std::min(xe2::kAgenticTurboMaxBatch, engine.max_decode_batch_));
            if (step.active()) {
                if (live_state && live_state->valid) {
                    live_state->tokens.insert(live_state->tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                }
                if (use_mtp) {
                    have_prefill_mtp_h = false;
                    last_accepted_toks = step.emitted_tokens;
                    last_accepted_pos = step.input_positions;
                }
                decode_steps += 1;
                total_drafted += step.forced_count;
                total_accepted += step.forced_count;
                pos += step.batch_size();
                cur_tok = step.next_token();
                const int n_emit = (int)step.emitted_tokens.size();
                for (int d = 0; d < n_emit && (int)gen.size() < max_tokens; ++d) {
                    const int tok = step.emitted_tokens[(size_t)d];
                    gen.push_back(tok);
                    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                    if (hit_eos) {
                        if (d + 1 < n_emit && live_state) live_state->invalidate();
                        break;
                    }
                }
                continue;
            }
        }
        int k_want = use_mtp ? std::min(mtp_k, std::min(remaining - 1, engine.max_seq_ - pos - 2)) : 0;
        if (k_want > 0) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> draft_toks(k_want);
            std::vector<std::vector<int>> q_ids(k_want);
            std::vector<std::vector<float>> q_probs(k_want);

            // Draft step 0: if coming straight from prefill, d_mtp_h_ was just updated at (n_prompt - 1)
            // -> run MTP final mixer on d_mtp_h_ via 1-token draft or feed last_accepted_toks!
            // Actually, feeding (last_accepted_toks, last_accepted_pos) with from_target_h=true
            // produces draft_toks[0] directly! Right after prefill, target_h at (n_prompt-1) is at
            // d_h_pre_mixer_[last_chunk - 1], so handle prefill cleanly by skipping MTP on step 0
            // (1 serial step) OR even cleaner: always feed the last prompt token + first_tok!
            if (have_prefill_mtp_h) {
                // Step 0 after prefill: d_mtp_h_ is already at (n_prompt-1) -> predict draft_toks[0]
                // by running a 1-step serial target first? Wait: even faster — just use 1 serial step
                // to prime d_h_pre_mixer_[0] (costs 1 step out of 128+ and keeps MTP 100% uniform!).
                have_prefill_mtp_h = false;
                int next_tok = 0;
                engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                     (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr,
                                     /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
                if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                    next_tok = io.thinking_budget->apply_step(next_tok);
                    if (io.structured) io.structured->accept(next_tok);
                } else {
                    if (do_sample) {
                        if (use_gpu_topk) {
                            engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                        } else {
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                        }
                    }
                    if (io.thinking_budget) io.thinking_budget->on_token(next_tok);
                }
                if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
                last_accepted_toks = {next_tok};
                last_accepted_pos  = {pos};
                decode_steps += 1;
                pos += 1;
                gen.push_back(next_tok);
                cur_tok = next_tok;
                emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
                continue;
            }

            // Produce draft_toks[0] from target's d_h_pre_mixer_[0..n_feed-1] + last_accepted_toks
            const bool sample_draft = do_sample && !sp.has_penalties() && !io.structured;
            int d0_greedy = 0;
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               &d0_greedy, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
            if (!sample_draft) {
                draft_toks[0] = d0_greedy;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                draft_toks[0] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                               q_ids[0], q_probs[0]);
            } else {
                engine.read_all_logits(logits_host.data(), 1);
                draft_toks[0] = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }

            // Chain draft_toks[1..k_want-1] using MTP's own d_mtp_h_
            for (int d = 1; d < k_want; ++d) {
                int dp = pos + d - 1;
                int dt = draft_toks[d - 1];
                int dg = 0;
                engine.mtp_forward(&dt, &dp, 1, /*from_target_h=*/false,
                                   &dg, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                if (!sample_draft) {
                    draft_toks[d] = dg;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[d] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                                   q_ids[d], q_probs[d]);
                } else {
                    engine.read_all_logits(logits_host.data(), 1);
                    draft_toks[d] = sampler.sample_one(logits_host.data(), vocab_size, sp);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

            // Verify batch [cur_tok, draft_toks[0..k_want-1]] at [pos .. pos+k_want]
            auto tv0 = std::chrono::steady_clock::now();
            int M_ver = 1 + k_want;
            std::vector<int> v_toks(M_ver), v_pos(M_ver), next_toks(M_ver);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int d = 0; d < k_want; ++d) {
                v_toks[1 + d] = draft_toks[d];
                v_pos[1 + d] = pos + 1 + d;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), M_ver, next_toks.data(),
                                 /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);

            std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), M_ver);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    draft_toks.data(), k_want, sp, *io.structured, eos_ids, io.thinking_budget.get());
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int d = 0; d < k_want; ++d) {
                    if (next_toks[d] == draft_toks[d]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* rv = topk_vals.data() + (size_t)d * 64;
                    const int*   ri = topk_idxs.data() + (size_t)d * 64;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(rv, ri, 64, draft_toks[d],
                                                             q_ids[d].data(), q_probs[d].data(),
                                                             (int)q_ids[d].size(), sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const float* rv = topk_vals.data() + (size_t)k_want * 64;
                    const int*   ri = topk_idxs.data() + (size_t)k_want * 64;
                    bonus = sampler.sample_from_topk(rv, ri, 64, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), M_ver);
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* row = logits_host.data() + (size_t)d * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, draft_toks[d], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k_want * vocab_size, vocab_size, sp);
                }
            }
            accept_phase.reset();
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            // Commit the (1 + n_acc) accepted input tokens to PLE conv ring, GDN S_state & token_history_!
            auto tc0 = std::chrono::steady_clock::now();
            if (io.thinking_budget && !io.structured) io.thinking_budget->apply_verify(draft_toks.data(), n_acc, bonus);
            engine.commit_verify(v_toks.data(), pos, 1 + n_acc, /*defer=*/true);
            if (live_state && live_state->valid) {
                for (int cc = 0; cc < 1 + n_acc; ++cc) live_state->tokens.push_back(v_toks[cc]);
            }
            auto tc1 = std::chrono::steady_clock::now();
            commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

            decode_steps += 1;
            total_drafted += k_want;
            if (k_want > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int d = 0; d < k_want && d < 8; ++d) {
                if (d <= n_acc) mtp_reached[d] += 1;
                if (d < n_acc)  mtp_acc_d[d] += 1;
            }

            last_accepted_toks.clear();
            last_accepted_pos.clear();
            for (int d = 0; d < n_acc; ++d) {
                last_accepted_toks.push_back(draft_toks[d]);
                last_accepted_pos.push_back(pos + d);
            }
            last_accepted_toks.push_back(bonus);
            last_accepted_pos.push_back(pos + n_acc);

            for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                gen.push_back(draft_toks[d]);
                emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk && !gpu_nucleus) ? logits_host.data() : nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk || gpu_nucleus);
            if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                next_tok = io.thinking_budget->apply_step(next_tok);
                if (io.structured) io.structured->accept(next_tok);
            } else {
                if (do_sample) {
                    if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                    } else if (gpu_nucleus) {
                        if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                            xe2::GpuTop64Mass g;
                            engine.read_top64_and_mass(sp.temperature, g);
                            if (!sampler.sample_nucleus_from_topk(g, vocab_size, sp, next_tok)) {
                                engine.read_all_logits(logits_host.data(), 1);
                                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
                                nucleus_fallbacks += 1;
                            }
                        }
                    } else {
                        next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    }
                }
                if (io.thinking_budget) io.thinking_budget->on_token(next_tok);
            }
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    engine.flush_async_prefix_entry();
    if (use_mtp && live_state && live_state->valid && !last_accepted_toks.empty()) {
        try {
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
        } catch (...) {
            live_state->has_mtp = false;
        }
    }
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d steps]", nucleus_fallbacks);
        if (total_drafted > 0) {
            std::printf(" [mtp-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit=%.2fms | by_d:",
                        mtp_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < mtp_k && d < 8; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, mtp_acc_d[d], mtp_reached[d],
                            mtp_reached[d] > 0 ? 100.0 * mtp_acc_d[d] / mtp_reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Command lists recorded so far on every device the engine drives (the drafter shares rank 0's runtime).
static uint64_t graph_records(const xe2::Qwen4Engine& e) { return e.l0_.records_; }
static uint64_t graph_records(const xe2::Qwen4TPGroup& g) {
    uint64_t n = 0;
    for (const auto& l : g.l0s_) n += l->records_;
    return n;
}
static uint64_t graph_records(const xe2::Qwen4PPGroup& g) {
    uint64_t n = 0;
    for (const auto& l : g.l0s_) n += l->records_;
    return n;
}

// DFlash-2 block drafting for Qwen4 (RadixArk/Qwen4-35B-A3B-Dflash2). Each step: the drafter proposes K tokens
// after cur_tok, one M=1+K target pass verifies them, commit_verify keeps the accepted prefix (GDN state, conv and
// PLE rings; nothing else may run the target between verify and commit), and the committed rows' target taps
// extend the drafter context. Greedy output equals serial greedy when verify rows are M-invariant (the
// wave-5 base routing for M<=8). Sampled decoding uses Leviathan/Chen acceptance against the selector's q.
// XE_DFLASH_ADAPTIVE_K=1: the target verifies only the first k <= K drafts (Qwen4AdaptiveK, an exact stopping rule).
// XE_ASYNC_COMMIT=1: commit_verify + ingest_context are submitted without a host wait; the next propose() syncs once.
template <typename EngineT>
static int run_qwen4_dflash2_session(EngineT& engine,
                                     xe2::Qwen4DFlash2Drafter& df,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int dflash_k,
                                     int suffix_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {},
                                     xe2::Q4PrefixCache* prefix_cache = nullptr,
                                     xe2::Q4LiveSlotState* live_state = nullptr,
                                     Qwen4PromptVision* vision = nullptr,
                                     int system_prefix_tokens = 0,
                                     int prefill_layer_slice = 0,
                                     int dflash_k_full = 0) {
    const std::span<const xe2::Qwen4ImageKey> image_keys = vision ? std::span<const xe2::Qwen4ImageKey>(vision->keys)
                                                                 : std::span<const xe2::Qwen4ImageKey>{};
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    const xe2::SamplingParams draft_sp = xe2::structured_draft_sampling(sp, io.structured);
    if (!io.quiet && !io.structured && sp.temperature > 0.0f && !sp.has_penalties() && (sp.top_k < 1 || sp.top_k > 64)) {
        throw std::runtime_error("DFlash-2 sampled decoding needs top_k in 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use greedy or set top_k");
    }
    const int n_prompt = (int)prompt.size();
    int cached_tokens = 0;
    const bool pc_on = (prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    if (pc_on) {
        int live_len = live_state ? live_state->match_strict_prefix(prompt, false, true, image_keys, engine.gdn_state_dtype()) : 0;
        auto snap = prefix_cache->find_best(prompt, false, true,
                                            xe2::q4_request_split(prompt, system_prefix_tokens), image_keys, engine.gdn_state_dtype());
        if (live_state) live_state->invalidate();
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
            df.observe_tokens(prompt.data() + live_len, (int)prompt.size() - live_len);
        } else if (snap && snap_len > 0) {
            engine.restore_prefix_entry(*snap);
            df.restore_kv_snapshot(snap->df_k_cache, snap->df_v_cache);
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            df.reset_state();
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Miss;
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
        df.reset_state();
        df.observe_tokens(prompt.data(), (int)prompt.size()); // compact draft head: prompt ids join the ring
    }
    if (vision && vision->context.active()) {
        vision->encode_suffix(cached_tokens);
        engine.set_vision_context(vision->context);
    } else {
        engine.clear_vision_context();
    }
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    xe2::Sampler sampler(sp, prompt);
    const int sel_k = df.cfg().selector_top_k;
    const int k_blk = df.max_draft();
    const bool env_suffix_off = (std::getenv("XE_DFLASH_SUFFIX") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_SUFFIX")) == "0");
    const bool env_suffix_on  = (std::getenv("XE_DFLASH_SUFFIX") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_SUFFIX")) == "1");
    // dflash_k_full > dflash_k: the C = 1 locality ceiling (plan_locality_k) may lift the per-step draft count from
    // dflash_k up to dflash_k_full while the request's experts repeat and drafts keep being accepted.
    const int dflash_k_req = std::max(dflash_k, dflash_k_full);
    const int req_k_total = (dflash_k_req > k_blk) ? std::max(dflash_k_req, suffix_k) : (dflash_k_req + suffix_k);
    const int k_max = std::clamp(std::min({req_k_total, engine.max_decode_batch_ - 1,
                                           xe2::Qwen4Engine::kMaxSingleVerifyM - 1,
                                           xe2::Qwen4AdaptiveK::kMaxK}),
                                 1, xe2::Qwen4AdaptiveK::kMaxK);
    const int k_df_max = std::clamp(dflash_k, 1, std::min(k_blk, k_max));
    const int k_df_full = std::clamp(dflash_k_req, k_df_max, std::max(k_df_max, std::min(k_blk, k_max)));
    xe2::Qwen4LocalityKCeiling k_ceiling(k_df_max, k_df_full);
    const bool use_suffix = !env_suffix_off && (suffix_k > 0 || env_suffix_on || k_max > k_blk);
    const int suffix_ext_cap = use_suffix
        ? (suffix_k > 0 ? std::min(suffix_k, k_max) : k_max)
        : 0;
    const bool use_chain = df.chain_enabled() && (k_max > k_blk);
    const bool force_chain = (std::getenv("XE_DFLASH_CHAIN_FORCE") != nullptr &&
                              std::string(std::getenv("XE_DFLASH_CHAIN_FORCE")) == "1");
    // Suffix-first steps verify a suffix match instead of a GPU draft: the 6-gram / 8-token fast path when K runs
    // past the drafter block, or the --suffix-draft cascade (K_skip = XE_DFLASH_SUFFIX_SKIP, with backoff).
    const bool no_suffix_first = std::getenv("XE_DFLASH_NO_SUFFIX_FIRST") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_NO_SUFFIX_FIRST")) == "1";
    xe2::SuffixCascade cascade(xe2::suffix_cascade_config(use_suffix ? suffix_k : 0, use_suffix && (k_max > k_blk),
                                                          no_suffix_first));

    xe2::host_profile_reset();
    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + k_max) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + k_max) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + k_max) * 64);

    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    // The system split is only forced when a snapshot of it would actually be stored, so a request
    // whose capture cannot fit the budget runs unperturbed instead of regrouping its GDN rows.
    auto snapshot_fits = [&](int len) {
        if (!pc_on || len <= 0) return false;
        return engine.prefix_snapshot_bytes(len, false) + df.kv_snapshot_bytes(len) <= prefix_cache->max_bytes();
    };
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        pc_on ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens, snapshot_fits);
    xe2::Q4DFlashIngestTracker df_ingest = xe2::Q4DFlashIngestTracker::from_cached(
        cached_tokens, df.cfg().sliding_window);
    int pos = cached_tokens;
    int first_tok = 0;
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((pc_on && plan.system_len == 0) ? prefix_cache : nullptr, prompt, cached_tokens, image_keys);
    struct PendingDfCtx { bool armed = false; int pos0 = 0; int n = 0; int r0 = 0; };
    PendingDfCtx pending_df_ctx;
    const bool defer_ctx = df.defer_ctx();
    const bool defer = df.async_commit();
    auto flush_pending_df_ctx = [&](bool async_ok) {
        if (!pending_df_ctx.armed) return;
        const PendingDfCtx p = pending_df_ctx;
        pending_df_ctx.armed = false;
        df.ingest_context(p.pos0, p.n, p.r0, async_ok && defer);
    };
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        if (pc_on) chunk = xe2::q4_vision_chunk_tokens(pos, chunk, prefill_chunk, image_keys, false, plan, snapshot_fits);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        if (!is_last && prefill_layer_slice == 0) {
            const int next_pos = pos + chunk;
            int next_chunk = (plan.system_len > 0)
                ? plan.clamp_chunk_end(next_pos, std::min(prefill_chunk, n_prompt - next_pos))
                : checkpoint.chunk_size(next_pos, prefill_chunk);
            if (pc_on) next_chunk = xe2::q4_vision_chunk_tokens(next_pos, next_chunk, prefill_chunk, image_keys, false, plan, snapshot_fits);
            if (next_chunk > 16) engine.set_next_prefill_hint(prompt.data(), n_prompt, next_pos, next_chunk);
        }
        int out_tok = 0;
        float* df_dump_logits = (is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()))
                                ? logits_host.data() : nullptr;
        if (prefill_layer_slice > 0) {
            xe2::PrefillSliceState sl;
            sl.begin_chunk(0, pos, pos + chunk, engine.cfg_.num_layers, prefill_layer_slice, is_last,
                           engine.cfg_.ple_layer_idx);
            while (sl.in_flight()) {
                const xe2::LayerSlicePlan sp_slice = sl.next_slice();
                const bool want_lm = sp_slice.is_last_slice && is_last;
                engine.prefill_chunk_layer_slice(&prompt[pos], positions_buf.data(), chunk,
                                                 sp_slice.layer_begin, sp_slice.layer_end,
                                                 want_lm ? &out_tok : nullptr, want_lm,
                                                 want_lm ? df_dump_logits : nullptr,
                                                 /*compute_topk=*/use_gpu_topk);
                sl.complete_slice(sp_slice);
            }
        } else {
            engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                                 is_last ? &out_tok : nullptr,
                                 /*compute_lm_head=*/is_last,
                                 df_dump_logits,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
        }
        int df_first = 0, df_last = 0;
        if (xe2::Q4DFlashIngestTracker::chunk_span(
                pos, pos + chunk, plan, n_prompt,
                df.cfg().sliding_window, prefill_chunk, pc_on, df_first, df_last)) {
            const int r0 = df_first - pos;
            const int n_ing = df_last - df_first;
            if (is_last && defer_ctx) {
                pending_df_ctx = {true, df_first, n_ing, r0};
            } else {
                df.ingest_context(df_first, n_ing, r0);
                df_ingest.record_ingest(df_first, df_last);
            }
        }
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (io.structured) {
                first_tok = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size, nullptr, 0,
                    sp, *io.structured, eos_ids, io.thinking_budget.get()).bonus;
            } else if (!do_sample) {
                first_tok = out_tok;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else {
                first_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
        } else if (pc_on) {
            // Save system / ladder / tail checkpoints whenever the drafter's sliding window is complete at `take`.
            const int take = plan.checkpoint_len(pos + chunk, prefill_chunk);
            if (take > 0 &&
                df_ingest.ring_complete(take, df.cfg().sliding_window) &&
                xe2::q4_image_prefix_boundary(image_keys, take, false) &&
                engine.prefix_snapshot_bytes(take, false) + df.kv_snapshot_bytes(take) <= prefix_cache->max_bytes()) {
                try {
                    auto entry = engine.capture_prefix_prefix(prompt, take, false);
                    const auto prefix_images = xe2::q4_prefix_images(image_keys, take);
                    entry->images.assign(prefix_images.begin(), prefix_images.end());
                    entry->has_dflash = true;
                    df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
                    entry->split_len = plan.split_len_for(take);
                    prefix_cache->put(std::move(entry));
                } catch (...) {}
            }
        }
        pos += chunk;
        // A non-last end needs a complete sliding window at `pos`; the last end is saved here unless its
        // drafter context is deferred, in which case it is saved after the flush below.
        if (is_last ? !defer_ctx : df_ingest.ring_complete(pos, df.cfg().sliding_window))
            checkpoint.save_dflash(pos, engine, df);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (io.thinking_budget && !io.structured) first_tok = io.thinking_budget->apply_step(first_tok);
    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int reached[16] = {0}, acc_d[16] = {0};
    int suffix_first_steps = 0, suffix_first_toks = 0;
    int suffix_ext_steps = 0, suffix_ext_toks = 0;
    int chain_b2_steps = 0, chain_b2_toks = 0;
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);
    if (pc_on && defer_ctx) {
        flush_pending_df_ctx(false);
        checkpoint.save_dflash(pos, engine, df);
    }
    if (live_state && pc_on) {
        live_state->tokens = prompt;
        live_state->images.assign(image_keys.begin(), image_keys.end());
        live_state->has_mtp = false;
        live_state->has_dflash = true;
        live_state->gdn_state_dtype = engine.gdn_state_dtype();
        live_state->valid = true;
    }
    if (pc_on && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, false) + df.kv_snapshot_bytes(n_prompt) <= prefix_cache->max_bytes()) {
        try {
            auto entry = engine.capture_prefix_entry(prompt, false);
            entry->images.assign(image_keys.begin(), image_keys.end());
            entry->has_dflash = true;
            df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            entry->split_len = plan.split_len_for(n_prompt);
            prefix_cache->put(std::move(entry));
        } catch (...) {}
    }

    xe2::SuffixDrafter suffix(3, 8);
    if (use_suffix) {
        const int idx_start = std::max(0, n_prompt - 32768);
        suffix.ingest(prompt.data() + idx_start, (size_t)(n_prompt - idx_start));
        suffix.ingest(&first_tok, 1);
    }

    std::vector<int> draft_toks((size_t)k_max), q_ids((size_t)k_max * sel_k);
    std::vector<float> q_probs((size_t)k_max * sel_k), conf((size_t)k_max);
    std::vector<uint8_t> draft_is_suffix((size_t)k_max, 0);
    std::vector<int> v_toks((size_t)k_max + 1), v_pos((size_t)k_max + 1), next_toks((size_t)k_max + 1);
    const bool adaptive = df.adaptive_k();
    xe2::Qwen4AdaptiveK policy;
    // XE_ADAPTIVE_K_U=1: price verify rows at the request's expert locality (VerifyFeedback::unique_experts).
    static const bool adaptive_u = xe2::adaptive_k_u_enabled();
    if (adaptive && adaptive_u) policy.enable_expert_union(engine.cfg_.num_experts, engine.cfg_.top_k);
    xe2::Qwen4VerifyCost& cost = df.verify_cost();
    int k_hist[16] = {0};

    bool prefetched_propose = false;
    bool prefetched_eager = false;
    int  prefetched_k = 0;
    xe2::SuffixMatch prefetched_suffix_first{};

    xe2::host_profile_reset();
    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int remaining = max_tokens - (int)gen.size();
        if (xe2::agentic_turbo_enabled(io.structured)) {
            const auto step = xe2::step_forced_run(
                cur_tok, pos, remaining, engine.max_seq_,
                sampler, sp, io.structured, eos_ids, io.thinking_budget.get(),
                logits_host.data(), vocab_size,
                [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                    if (prefetched_propose && !prefetched_eager) df.sync_propose();
                    prefetched_propose = false;
                    prefetched_suffix_first = {};
                    flush_pending_df_ctx(false);
                    if (fm == 1) {
                        engine.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                        df.ingest_context(f_pos[0], 1, 0, /*defer=*/false);
                    } else {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                        engine.commit_verify(f_toks, f_pos[0], fm, defer);
                        df.ingest_context(f_pos[0], fm, 0, defer);
                    }
                },
                std::min(xe2::kAgenticTurboMaxBatch, engine.max_decode_batch_));
            if (step.active()) {
                if (use_suffix) suffix.ingest(step.emitted_tokens.data(), step.emitted_tokens.size());
                if (live_state && live_state->valid) {
                    live_state->tokens.insert(live_state->tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                }
                decode_steps += 1;
                total_drafted += step.forced_count;
                total_accepted += step.forced_count;
                pos += step.batch_size();
                cur_tok = step.next_token();
                const int n_emit = (int)step.emitted_tokens.size();
                for (int d = 0; d < n_emit && (int)gen.size() < max_tokens; ++d) {
                    const int tok = step.emitted_tokens[(size_t)d];
                    gen.push_back(tok);
                    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                    if (hit_eos) {
                        if (d + 1 < n_emit && live_state) live_state->invalidate();
                        break;
                    }
                }
                continue;
            }
        }
        const int k_cap = std::min({k_max, remaining - 1, engine.max_seq_ - pos - 2});
        if (k_cap <= 0) {
            if (prefetched_propose && !prefetched_eager) df.sync_propose();
            prefetched_propose = false;
            prefetched_suffix_first = {};
            flush_pending_df_ctx(false);
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true, nullptr, /*is_verify=*/false,
                                 /*compute_topk=*/use_gpu_topk);
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1);
                next_tok = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size, nullptr, 0,
                    sp, *io.structured, eos_ids, io.thinking_budget.get()).bonus;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else if (do_sample) {
                engine.read_all_logits(logits_host.data(), 1);
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            if (io.thinking_budget && !io.structured) next_tok = io.thinking_budget->apply_step(next_tok);
            df.ingest_context(pos, 1, 0);
            if (use_suffix) suffix.ingest(&next_tok, 1);
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        flush_pending_df_ctx(true);
        const int k_df_cap = std::min(k_ceiling.cap(), k_cap);
        auto td0 = std::chrono::steady_clock::now();
        int k = 0;
        bool used_suffix_first_step = false;
        bool used_chain_step = false;
        if (prefetched_suffix_first.num_draft > 0) {
            // Zero-GPU-draft Suffix-First fast path: exact >=6-gram match directly supplies 8..15 draft tokens!
            k = std::min(prefetched_suffix_first.num_draft, k_cap);
            for (int d = 0; d < k; ++d) {
                draft_toks[(size_t)d] = prefetched_suffix_first.tokens[(size_t)d];
                draft_is_suffix[(size_t)d] = 1;
            }
            prefetched_suffix_first = {};
            used_suffix_first_step = true;
            suffix_first_steps += 1;
            suffix_first_toks  += k;
        } else {
            const bool need_conf = adaptive || use_chain || use_suffix;
            if (prefetched_propose) {
                if (!prefetched_eager) df.sync_propose();
                df.propose_finish(prefetched_k, draft_sp, sampler, draft_toks.data(), q_ids.data(), q_probs.data(),
                                  need_conf ? conf.data() : nullptr);
                prefetched_propose = false;
            } else {
                // Always the k_df_cap-draft graph; adaptive K then verifies a prefix of the drafts.
                df.propose(cur_tok, pos, k_df_cap, draft_sp, sampler, draft_toks.data(), q_ids.data(), q_probs.data(),
                           need_conf ? conf.data() : nullptr);
            }
            const int k1 = adaptive ? policy.choose(conf.data(), k_df_cap, cost) : k_df_cap;
            for (int d = 0; d < k1; ++d) draft_is_suffix[(size_t)d] = 0;
            k = k1;

            // Hybrid Extension Stage A: zero-GPU-cost Suffix Continuation after Block 1 (up to k_cap <= 15).
            if (use_suffix && k1 == k_df_cap && k < k_cap) {
                const int s_budget = std::min(suffix_ext_cap, k_cap - k);
                auto sm = suffix.match_tail(draft_toks.data(), k, s_budget, /*min_match_n=*/3);
                if (sm.num_draft > 0) {
                    const int s_take = adaptive
                        ? policy.choose_suffix_ext(conf.data(), k, sm.num_draft, sm.match_len, cost)
                        : sm.num_draft;
                    for (int j = 0; j < s_take; ++j) {
                        draft_toks[(size_t)(k + j)] = sm.tokens[(size_t)j];
                        draft_is_suffix[(size_t)(k + j)] = 1;
                    }
                    if (s_take > 0) {
                        k += s_take;
                        suffix_ext_steps += 1;
                        suffix_ext_toks  += s_take;
                    }
                }
            }

            // Hybrid Extension Stage B: adaptive 2-Block Chained DFlash-2 (K2 = 1..7 -> total K <= 14..15)
            // when Block 1 confidence predicts high continuation probability and suffix did not already extend.
            if (use_chain && k == k1 && k1 == k_blk && k < k_cap) {
                const int k2_cap = std::min(k_blk, k_cap - k1);
                const double d2_est = (decode_steps > 0)
                    ? std::clamp(draft_ms / std::max(1, decode_steps), 0.5, 4.0)
                    : 1.37;
                const int k2_want = force_chain
                    ? k2_cap
                    : (adaptive ? policy.should_chain_block2(conf.data(), k1, k2_cap, d2_est, cost) : k2_cap);
                if (k2_want > 0) {
                    auto tb2_0 = std::chrono::steady_clock::now();
                    df.propose_chained(pos, k1, draft_toks[(size_t)(k1 - 1)], k2_cap, draft_sp, sampler,
                                       draft_toks.data() + k1,
                                       q_ids.data() + (size_t)k1 * sel_k,
                                       q_probs.data() + (size_t)k1 * sel_k,
                                       conf.data() + k1);
                    auto tb2_1 = std::chrono::steady_clock::now();
                    const double b2_ms = std::chrono::duration<double, std::milli>(tb2_1 - tb2_0).count();
                    const int k2_use = (adaptive && !force_chain)
                        ? policy.choose_block2_prefix(conf.data(), k1, conf.data() + k1, k2_cap, b2_ms, cost)
                        : k2_want;
                    for (int j = 0; j < k2_use; ++j) draft_is_suffix[(size_t)(k1 + j)] = 0;
                    k = k1 + k2_use;
                    used_chain_step = true;
                    chain_b2_steps += 1;
                    chain_b2_toks  += k2_use;
                    if (use_suffix && k2_use == k2_cap && k < k_cap) {
                        const int s_budget = std::min(suffix_ext_cap, k_cap - k);
                        auto sm = suffix.match_tail(draft_toks.data(), k, s_budget, /*min_match_n=*/3);
                        if (sm.num_draft > 0) {
                            const int s_take = adaptive
                                ? policy.choose_suffix_ext(conf.data(), k, sm.num_draft, sm.match_len, cost)
                                : sm.num_draft;
                            for (int j = 0; j < s_take; ++j) {
                                draft_toks[(size_t)(k + j)] = sm.tokens[(size_t)j];
                                draft_is_suffix[(size_t)(k + j)] = 1;
                            }
                            if (s_take > 0) {
                                k += s_take;
                                suffix_ext_steps += 1;
                                suffix_ext_toks  += s_take;
                            }
                        }
                    }
                }
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        const uint64_t rec0 = adaptive ? graph_records(engine) : 0;
        const int m_ver = 1 + k;
        v_toks[0] = cur_tok;
        v_pos[0] = pos;
        for (int d = 0; d < k; ++d) {
            v_toks[1 + d] = draft_toks[d];
            v_pos[1 + d] = pos + 1 + d;
        }
        engine.forward_batch(v_toks.data(), v_pos.data(), m_ver, next_toks.data(),
                             /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);
        std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
        int n_acc = 0;
        int bonus = 0;
        if (io.structured) {
            engine.read_all_logits(logits_host.data(), m_ver);
            const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                draft_toks.data(), k, sp, *io.structured, eos_ids, io.thinking_budget.get());
            n_acc = verdict.accepted;
            bonus = verdict.bonus;
        } else if (!do_sample) {
            while (n_acc < k && next_toks[n_acc] == draft_toks[n_acc]) ++n_acc;
            bonus = next_toks[n_acc];
        } else {
            if (use_gpu_topk) engine.read_topk_logits(m_ver, 64, topk_vals.data(), topk_idxs.data());
            else engine.read_all_logits(logits_host.data(), m_ver);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                int repl = 0;
                bool accepted = false;
                if (draft_is_suffix[(size_t)d]) {
                    accepted = use_gpu_topk
                        ? sampler.verify_draft_token_topk(topk_vals.data() + (size_t)d * 64,
                              topk_idxs.data() + (size_t)d * 64, 64, draft_toks[d], sp, repl)
                        : sampler.verify_draft_token(logits_host.data() + (size_t)d * vocab_size,
                              vocab_size, draft_toks[d], sp, repl);
                } else {
                    const auto* ids = q_ids.data() + (size_t)d * sel_k;
                    const auto* probs = q_probs.data() + (size_t)d * sel_k;
                    accepted = use_gpu_topk
                        ? sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                              topk_idxs.data() + (size_t)d * 64, 64, draft_toks[d], ids, probs, sel_k, sp, repl)
                        : sampler.verify_draft_token_dist(logits_host.data() + (size_t)d * vocab_size,
                              vocab_size, draft_toks[d], ids, probs, sel_k, sp, repl);
                }
                if (accepted) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = use_gpu_topk
                    ? sampler.sample_from_topk(topk_vals.data() + (size_t)k * 64, topk_idxs.data() + (size_t)k * 64, 64, sp)
                    : sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
        }
        accept_phase.reset();
        auto tv1 = std::chrono::steady_clock::now();
        const double step_verify_ms = std::chrono::duration<double, std::milli>(tv1 - td1).count();
        verify_ms += step_verify_ms;

        xe2::VerifyFeedback feedback;
        feedback.num_draft = k;
        feedback.num_accepted = n_acc;
        feedback.verify_ms = step_verify_ms;
        feedback.accepted_nodes[0] = 0;
        for (int d = 0; d < n_acc && d + 1 < xe2::kMaxDraftNodes; ++d) feedback.accepted_nodes[(size_t)d + 1] = d + 1;
        if constexpr (requires { engine.last_unique_experts_mean(); }) {
            feedback.unique_experts = engine.last_unique_experts_mean();
        }
        suffix.on_verify_result(feedback);
        // History for the next step's choices (adaptive K, the locality ceiling, the suffix cascade), updated before
        // the next step's propose or suffix lookup is submitted below.
        double step_rho = 0.0;
        if (adaptive) {
            policy.observe(k, n_acc);
            // 0 unless XE_ADAPTIVE_K_U=1 and the step has telemetry: then cost.observe sees the sample at rho = 1.
            step_rho = policy.observe_experts(m_ver, feedback.unique_experts);
        }
        if (!used_suffix_first_step) k_ceiling.observe(k, n_acc, policy.rho(), policy.rho_samples());
        if (used_suffix_first_step) cascade.observe_bypass(k, n_acc);
        else cascade.observe_gpu_step();
        static const bool log_verify_feedback_ue = xe2::env_flag_on("XE_LOG_UNIQUE_EXPERTS");
        if (log_verify_feedback_ue) {
            std::fprintf(stderr, "[VerifyFeedback] drafted=%d accepted=%d verify_ms=%.3f unique_experts=%d\n",
                         feedback.num_draft, feedback.num_accepted, feedback.verify_ms, feedback.unique_experts);
        }

        if (io.thinking_budget && !io.structured) io.thinking_budget->apply_verify(draft_toks.data(), n_acc, bonus);
        engine.commit_verify(v_toks.data(), pos, 1 + n_acc, defer);
        df.ingest_context(pos, 1 + n_acc, 0, defer); // taps of the committed verify rows 0..n_acc (recorded for 1..16!)

        // Update suffix index (~1 us) and IMMEDIATELY submit the next step's propose_submit() onto the
        // replay queue BEFORE CPU token emission / SSE streaming / live_state bookkeeping so GPU
        // [commit_verify -> ingest_context -> next propose] runs with ZERO host idle gap!
        if (use_suffix) {
            if (n_acc > 0) suffix.ingest(draft_toks.data(), (size_t)n_acc);
            suffix.ingest(&bonus, 1);
        }
        bool will_stop = false;
        int next_gen_n = (int)gen.size();
        for (int d = 0; d < n_acc && next_gen_n < max_tokens; ++d) {
            ++next_gen_n;
            if (stop_on_eos && is_eos(draft_toks[d])) { will_stop = true; break; }
        }
        if (!will_stop && next_gen_n < max_tokens) {
            ++next_gen_n;
            if (stop_on_eos && is_eos(bonus)) will_stop = true;
        }
        const int next_pos = pos + 1 + n_acc;
        const int next_rem = max_tokens - next_gen_n;
        const int next_k_cap = std::min({k_max, next_rem - 1, engine.max_seq_ - next_pos - 2});
        const int next_k_df = std::min(k_ceiling.cap(), next_k_cap);
        if (!will_stop && next_gen_n < max_tokens && next_pos < engine.max_seq_ && next_k_cap > 0) {
            if (const int sb = cascade.budget(next_k_cap, suffix_ext_cap); sb > 0) {
                auto sm = suffix.match_tail(nullptr, 0, sb, cascade.config().min_match_n);
                if (cascade.take(sm)) prefetched_suffix_first = sm;
            }
            if (prefetched_suffix_first.num_draft == 0 && defer && next_k_df > 0) {
                prefetched_eager = !df.propose_submit(bonus, next_pos, next_k_df);
                prefetched_propose = true;
                prefetched_k = next_k_df;
            }
        }
        auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tv1).count();

        if (live_state && live_state->valid) {
            for (int cc = 0; cc < 1 + n_acc; ++cc) live_state->tokens.push_back(v_toks[cc]);
        }
        if (adaptive) {
            const double ms_d = std::chrono::duration<double, std::milli>(td1 - td0).count();
            const double ms_v = std::chrono::duration<double, std::milli>(tv1 - td1).count();
            const double ms_c = std::chrono::duration<double, std::milli>(tc1 - tv1).count();
            // A step that recorded a command list is not a timing sample; skip fixed_ms update on 0-draft / 2-block steps.
            if (graph_records(engine) == rec0) {
                const double fixed_obs = (used_suffix_first_step || used_chain_step) ? -1.0 : (ms_d + ms_c);
                cost.observe(m_ver, ms_v, fixed_obs, step_rho);
            }
        }
        if (k >= 1 && k < 16) k_hist[k] += 1;

        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;
        for (int d = 0; d < k && d < 16; ++d) {
            if (d <= n_acc) reached[d] += 1;
            if (d < n_acc)  acc_d[d] += 1;
        }
        for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
            gen.push_back(draft_toks[d]);
            emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos = next_pos;
        cur_tok = bonus;
    }
    if (prefetched_propose && !prefetched_eager) df.sync_propose();
    if (defer) engine.drain_deferred(); // the last step's commit / ingest
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit+ingest=%.2fms | by_d:",
                        k_max, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < k_max && d < 16; ++d) {
                if (reached[d] > 0 || d < k_df_max) {
                    std::printf(" d%d=%d/%d(%.0f%%)", d, acc_d[d], reached[d],
                                reached[d] > 0 ? 100.0 * acc_d[d] / reached[d] : 0.0);
                }
            }
            if (suffix_first_steps > 0 || suffix_ext_steps > 0 || chain_b2_steps > 0) {
                std::printf(" | ext: suf1=%d(%dt) suf_ext=%d(%dt) chain2=%d(%dt)",
                            suffix_first_steps, suffix_first_toks,
                            suffix_ext_steps, suffix_ext_toks,
                            chain_b2_steps, chain_b2_toks);
            }
            if (cascade.config().backoff) {
                std::printf(" | suffix-cascade: K_skip=%d standdowns=%d", cascade.config().min_match_n,
                            cascade.standdowns());
            }
            if (k_df_full > k_df_max) {
                std::printf(" | locality-K: %d..%d lifts=%d now=%d rho=%.2f", k_df_max, k_df_full, k_ceiling.lifts(),
                            k_ceiling.cap(), policy.rho());
            }
            std::printf("]");
        }
        std::printf("\n");
        if (adaptive && total_drafted > 0) {
            // drafted= above counts verified drafts; every step drafted k_cap.
            int k_steps = 0;
            for (int kk = 1; kk <= k_max && kk < 16; ++kk) k_steps += k_hist[kk];
            std::printf("[dflash-adaptive-k] avg_k=%.2f k_hist:", (double)total_drafted / std::max(1, k_steps));
            for (int kk = 1; kk <= k_max && kk < 16; ++kk) {
                if (k_hist[kk] > 0 || kk <= k_df_max) std::printf(" k%d=%d", kk, k_hist[kk]);
            }
            std::printf(" | ema_acc:");
            for (int d = 0; d < k_max && d < 16; ++d) {
                if (reached[d] > 0 || d < k_df_max) std::printf(" d%d=%.2f", d, policy.ema_acc(d));
            }
            std::printf(" | ver_ms:");
            // (n) = timing samples behind each entry; below 3 the entry comes from the prior or from neighbours.
            for (int m = 2; m <= k_max + 1 && m <= xe2::Qwen4VerifyCost::kMaxM; ++m) {
                if (cost.samples(m) > 0 || m <= k_df_max + 1) std::printf(" m%d=%.2f(%d)", m, cost.ver_ms(m), cost.samples(m));
            }
            std::printf(" fixed=%.2f\n", cost.fixed_ms());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

template <typename EngineT>
static int run_qwen4_any(EngineT& engine, xe2::Qwen4DFlash2Drafter* dflash, int dflash_k, int suffix_k,
                         const std::vector<int>& prompt, int prefill_chunk, int max_tokens, int mtp_k,
                         bool stop_on_eos, const std::set<int>& eos_ids, const xe2::SamplingParams& sp,
                         const std::string& dump_logits_path, const SessionIO& io = {},
                         xe2::Q4PrefixCache* prefix_cache = nullptr,
                         xe2::Q4LiveSlotState* live_state = nullptr,
                         Qwen4PromptVision* vision = nullptr,
                         int system_prefix_tokens = 0,
                         int prefill_layer_slice = 0,
                         int dflash_k_full = 0) {
    // CLI fails closed in run_main if --dflash has sampled top_k outside 1..64.
    // For HTTP requests (io.quiet) that explicitly pass top_k=0 or top_k>64, stay on DFlash-2 using
    // exact full-vocab Leviathan rejection sampling (never silently falling back to serial decode or
    // distorting the requested distribution), and log a per-request note.
    if (dflash && io.quiet && !io.structured && sp.temperature > 0.0f && !sp.has_penalties() &&
        !sp.reports_logprobs() && (sp.top_k < 1 || sp.top_k > 64)) {
        std::fprintf(stderr,
            "[dflash] note: sampled HTTP request has top_k=%d (outside GPU top-64 fast path); "
            "verifying via exact full-vocab Leviathan rejection sampling (pass top_k in 1..64 for fast GPU top-k)\n",
            sp.top_k);
    }
    if (dflash && xe2::structured_spec_allowed(io.structured) && !sp.reports_logprobs()) {
        return run_qwen4_dflash2_session(engine, *dflash, prompt, prefill_chunk, max_tokens, dflash_k, suffix_k,
                                         stop_on_eos, eos_ids, sp, dump_logits_path, io, prefix_cache, live_state,
                                         vision, system_prefix_tokens, prefill_layer_slice, dflash_k_full);
    }
    return run_qwen4_session(engine, prompt, prefill_chunk, max_tokens, mtp_k, stop_on_eos, eos_ids, sp,
                             dump_logits_path, io, prefix_cache, live_state, vision, system_prefix_tokens,
                             prefill_layer_slice);
}


static uint16_t eval_f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
}

static void eval_write_f16_rows(std::ofstream& ofs, const float* src, std::vector<uint16_t>& tmp, size_t n) {
    for (size_t i = 0; i < n; ++i) tmp[i] = eval_f32_to_f16(src[i]);
    ofs.write(reinterpret_cast<const char*>(tmp.data()), (std::streamsize)(n * sizeof(uint16_t)));
}

template <typename EngineT, typename StepFn, typename ResetFn, typename PrefillFn>
static int run_eval_seq_logits_impl(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                    int prefill_split, int prefill_chunk,
                                    StepFn&& step, ResetFn&& reset, PrefillFn&& prefill_step) {
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open --eval-seq-logits input: " + in_path);
    int32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int S = hdr[0], L = hdr[1];
    if (S <= 0 || L <= 0) throw std::runtime_error("--eval-seq-logits invalid shape");
    if (prefill_split < 0 || prefill_split >= L) {
        throw std::runtime_error("--eval-prefill-split must satisfy 0 < P < input L");
    }
    if (prefill_split > 0 && prefill_chunk <= 0) throw std::runtime_error("--eval-prefill-split needs a positive prefill chunk");
    std::vector<int32_t> ids((size_t)S * L);
    ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("--eval-seq-logits truncated input");
    const int V = engine.cfg_.vocab_size;
    const int Lout = L - prefill_split;
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open --eval-seq-logits output: " + out_path);
    int32_t ohdr[3] = {S, Lout, V};
    ofs.write(reinterpret_cast<const char*>(ohdr), sizeof(ohdr));

    std::vector<int> pos_buf((size_t)std::max(8, prefill_chunk)), out_tok(8);
    std::vector<float> lg_f32((size_t)8 * V);
    std::vector<uint16_t> lg_f16((size_t)8 * V);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < S; ++s) {
        reset();
        const int* seq = ids.data() + (size_t)s * L;
        for (int p0 = 0; p0 < prefill_split; p0 += prefill_chunk) {
            const int ch = std::min(prefill_chunk, prefill_split - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            prefill_step(seq + p0, pos_buf.data(), ch);
        }
        for (int p0 = prefill_split; p0 < L; p0 += 8) {
            int ch = std::min(8, L - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            step(seq + p0, pos_buf.data(), ch, out_tok.data(), lg_f32.data());
            eval_write_f16_rows(ofs, lg_f32.data(), lg_f16, (size_t)ch * V);
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (prefill_split > 0) {
        std::printf("[eval-seq-logits] S=%d L=%d P=%d scored_L=%d V=%d -> %s in %.2fs\n",
                    S, L, prefill_split, Lout, V, out_path.c_str(), dt);
    } else {
        std::printf("[eval-seq-logits] S=%d L=%d V=%d -> %s in %.2fs\n", S, L, V, out_path.c_str(), dt);
    }
    return 0;
}

template <typename EngineT, typename PrefillFn, typename ReadRowsFn, typename ResetFn>
static int run_eval_prefill_logits_impl(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                        int prefill_chunk, PrefillFn&& prefill_step, ReadRowsFn&& read_rows, ResetFn&& reset) {
    if (prefill_chunk <= 0) throw std::runtime_error("--eval-prefill-logits needs a positive prefill chunk");
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open --eval-prefill-logits input: " + in_path);
    int32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int S = hdr[0], L = hdr[1];
    if (S <= 0 || L <= 0) throw std::runtime_error("--eval-prefill-logits invalid shape");
    std::vector<int32_t> ids((size_t)S * L);
    ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("--eval-prefill-logits truncated input");
    const int V = engine.cfg_.vocab_size;
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open --eval-prefill-logits output: " + out_path);
    int32_t ohdr[3] = {S, L, V};
    ofs.write(reinterpret_cast<const char*>(ohdr), sizeof(ohdr));

    constexpr int kScoreRows = 8;
    std::vector<int> pos_buf((size_t)prefill_chunk);
    std::vector<float> lg_f32((size_t)kScoreRows * V);
    std::vector<uint16_t> lg_f16((size_t)kScoreRows * V);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < S; ++s) {
        reset();
        const int* seq = ids.data() + (size_t)s * L;
        for (int p0 = 0; p0 < L; p0 += prefill_chunk) {
            const int ch = std::min(prefill_chunk, L - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            prefill_step(seq + p0, pos_buf.data(), ch);
            for (int row0 = 0; row0 < ch; row0 += kScoreRows) {
                const int rows = std::min(kScoreRows, ch - row0);
                read_rows(row0, rows, lg_f32.data());
                eval_write_f16_rows(ofs, lg_f32.data(), lg_f16, (size_t)rows * V);
            }
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[eval-prefill-logits] S=%d L=%d V=%d chunk=%d -> %s in %.2fs\n",
                S, L, V, prefill_chunk, out_path.c_str(), dt);
    return 0;
}

template <typename EngineT>
static int run_qwen4_eval_seq_logits(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                     int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr,
                                 /*is_verify=*/true, /*compute_topk=*/false);
            engine.read_all_logits(logits, rows);
            engine.commit_verify(toks, pos[0], rows);
        },
        [&] { engine.reset_state(); },
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/false);
        });
}

static int run_qwen4_eval_prefill_logits(xe2::Qwen4Engine& engine, const std::string& in_path, const std::string& out_path,
                                         int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [&] { engine.reset_state(); });
}

static int run_qwen3_eval_seq_logits(xe2::Qwen3HybridEngine& engine, const std::string& in_path, const std::string& out_path,
                                     int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr, /*is_verify=*/true);
            engine.read_all_logits(logits, rows);
            engine.commit_gdn_state(pos[0], rows);
        },
        [&] { engine.reset_state(); },
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr, /*is_verify=*/false);
        });
}

static int run_qwen3_eval_prefill_logits(xe2::Qwen3HybridEngine& engine, const std::string& in_path, const std::string& out_path,
                                         int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr, /*is_verify=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [&] { engine.reset_state(); });
}

static int run_gemma4_eval_seq_logits(xe2::Gemma4Engine& engine, const std::string& in_path, const std::string& out_path,
                                      int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            // m_invariant keeps every row on the decode-invariant kernel path, so logits do not depend
            // on whether the row was reached alone or as one row of the 8-row evaluation batch.
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/true);
            engine.read_all_logits(logits, rows);
        },
        [] {},
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/false);
        });
}

static int run_gemma4_eval_prefill_logits(xe2::Gemma4Engine& engine, const std::string& in_path, const std::string& out_path,
                                          int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [] {});
}

static void print_usage() {
    std::fprintf(stderr,
        "xe-serve " XE_SERVE_VERSION " — Native Intel Xe2 Level-Zero Inference Engine\n\n"
        "Usage:\n"
        "  xe-serve --list-devices\n"
        "  xe-serve quickstart [--json] [--ram-gb N] [--vram-gb N] [--gpus N]\n"
        "  xe-serve inspect <model_dir> [--verify-sha256] [--json]\n"
        "  xe-serve repl --model <dir> [--system <text>] [--no-think] [--config <file.json>]\n"
        "  xe-serve agent|launch <harness> [--model <dir>] [--port 8000] [--max-seq N] [--idle-exit 15m | --keep] [--sync] [-- <args...>]\n"
        "  xe-serve env <harness|openai> [--port 8000] [--api-key <key>]\n"
        "  xe-serve stop [--port 8000] [--all]\n"
        "  xe-serve addon list | path|install|remove <loop|dflash> [--model <dir>] [--depth 2|3]\n"
        "  xe-serve [serve] --model <dir> [--serve] [--host 127.0.0.1] [--port 8000] [--served-model-name <id>]\n"
        "           [--api-key <key>] (or XE_API_KEY / XE_SERVE_API_KEY) [--idle-exit <duration>] [--cors-origin <origin>]\n"
        "           [--loop [DIR] [--loop-depth 2|3]] (experimental third-party Looped-Qwen4 add-on: layers 12-27 run 2-3x/tok;\n"
        "                                             T=3 ~half tok/s & +16.5 KiB VRAM/tok; install: xe-serve addon install loop)\n"
        "           [--vision <file_or_dir> | --no-vision] [--vision-residency vram|ram] [--image <path>] (Native Qwen4 Vision)\n"
        "           [--kernels <dir>] [--device 0] [--pp N|auto [--pp-split a[,b..]] [--devices csv|all]] [--max-seq 32768] [--kv-dtype bf16|bf16-shared|int8-shared]\n"
        "           [--kv-quant bf16|int8|int4|manifold_2b|manifold_3b|manifold_4b|manifold_5b|k8v4] (full-attention KV cache, default bf16.\n"
        "                                       Qwen4 MoE: all modes, auto int8 with --moe-cache-slots at --max-seq >= 32768;\n"
        "                                       int8 ~2.0x, k8v4 ~2.6x, manifold_5b ~3.1x, int4 ~3.6x, manifold_4b ~3.9x, manifold_3b ~5.1x, manifold_2b ~7.5x.\n"
        "                                       k8v4 (alias asym): K=int8 / V=manifold_4b, 1M context on one 32 GB card; --tp/--pp 1,\n"
        "                                       --max-concurrent 1 and no vision only.\n"
        "                                       Qwen3.5/3.8 hybrid: bf16|int8; Llama/Qwen dense: bf16|int8)\n"
        "           [--dflash2 <drafter_dir> [--dflash2-lmhead <c_int4.safetensors>] [--draft-k 1..15]] (also capped by the drafter's block_size - 1)\n"
        "           [--dflash [drafter_dir] [--dflash-k 1..15] [--dflash-vocab-map <ids.i32|auto>]] (alias --dflash-model; Qwen4 MoE and Qwen3.5/3.8 hybrid up to block_size - 1 <= 15, dense Gemma-4 1..7)\n"
        "           [--dspark 1..7] [--suffix-draft 1..15] [--prefill-chunk N (Qwen4 MoE up to 8192; Qwen3.5 hybrid and Gemma-4 E4B up to 4096, default auto)] [--int8-lm-head] [--bf16-hc] [--bf16-head] [--mtp-k 0..7] [--mtp-model <dir>] [--mtp-weights <file_or_dir>] [--lora <adapter_dir>] [--lora-scale <float>] [--no-mtp] [--vram-cap <GiB>] [--vram-reserve-mb N] [--moe-cache-slots <N|auto|off>] [--moe-cache-policy global|per-layer|rrip] [--moe-host-gb <GiB|auto>] [--moe-kv-lend 0|1] [--moe-hot-profile <path>] [--prefix-cache-mb N] [--prefix-cache-nvme-dir <dir>] [--prefix-cache-nvme-gb N] [--no-prefix-cache] [--no-update-check]\n           [--reasoning-effort off|low|high|xhigh] [--thinking-token-budget <N>] [--no-think]\n"
        "           [--chat <text> [--system <text>] | --prompt <text> | --prompt-ids <csv> | --prompt-file <path>]\n"
        "           [--max-tokens 128] [--greedy | --temp T --top-p P --top-k K --seed S]\n"
        "           [--min-p P] [--presence-penalty P] [--frequency-penalty P] [--repetition-penalty P]\n"
        "           [--cors-origin <origin>] [--force-spirv] [--stop-on-eos] [--version]\n\n"
        "  --sse-keep-alive-interval N   Idle streaming heartbeat in seconds (default: 30, 0 disables)\n"
        "  --response-history-mb N        Retained Responses history in MiB (default 512, 0 disables history)\n"
        "  --response-history-max-responses N  Retained response IDs (default 128, 0 disables history)\n"
        "  --response-history-max-expanded-mb N  Expanded input per stateful request in MiB (default 128)\n"
        "  --response-history-in-flight-mb N     Shared workspace budget in MiB (default 1024)\n"
        "  --response-history-ttl N       Response ID lifetime in seconds (default 3600, 0 disables expiry)\n"
        "  --vision-image-cache-mb N      Vision embedding cache in MiB (default 512, 0 disables cache)\n"
        "  --header-timeout D            Max time for a client to send a complete request line and headers (default: 15s)\n"
        "  --keep-alive-timeout D        Max idle wait for the next request on a kept-alive connection (default: 15s)\n"
        "  --request-timeout D           Max time to receive a whole request, body included (default: 300s; streams are not bound)\n"
        "  --kv-unified / --no-kv-unified  Qwen4 MoE: hardware-MMU 2 MiB paged unified KV pool shared across all\n"
        "                                serving slots (Issue #25). Default ON on one GPU (not with --loop); --tp/--pp: ON when --max-concurrent > 1.\n"
        "  --kv-pool-mb N                Cap unified paged KV pool size in MiB (0 = auto-size from free VRAM).\n"
        "  --vram-reserve-mb N           Driver/runtime VRAM headroom kept free during allocation and auto-sizing\n"
        "                                (128..16384 MiB, default 1024; env when the flag is omitted: XE_VRAM_RESERVE_MB).\n"
        "  --vision-residency vram|ram   Qwen4 only: where the native Vision weights (851.8 MiB BF16) live. vram (default) keeps\n"
        "                                them resident in VRAM (~1.0 GiB with scratch). ram keeps them in host RAM and stages one group\n"
        "                                at a time through a 58.5 MiB VRAM arena while an image encodes, then releases it: no weight\n"
        "                                VRAM between images. Each image pays the host-to-device copy and needs up to 620 MiB of free\n"
        "                                VRAM while it encodes (default XE_VISION_MAX_PIXELS); the expert-cache auto-sizer reserves that\n"
        "                                room instead of 1 GiB. Env when the flag is omitted: XE_VISION_RESIDENCY.\n"
        "  --decode-steps-per-prefill N  With --max-concurrent > 1: decode steps between two prefill chunks while\n"
        "                                slots are answering (1..64, default 1 = strict alternation)\n"
        "  --prefill-layer-slice N       Qwen4 single-GPU: slice each prefill chunk at N-layer boundaries (0 = off, 1..num_layers up to 64;\n"
        "                                env alias XE_PREFILL_LAYER_SLICE=N) so concurrent decode interleaves between\n"
        "                                layer slices (<= 15 ms p99 TBT target during long prefill; bit-exact ndiff = 0).\n"
        "                                Rejects --pp, --tp > 1, and --loop.\n"
        "  --print-tokens               Print numeric token IDs in --prompt/--chat instead of decoded text\n"
        "  --eval-seq-logits IN OUT     Write teacher-forced decode/verify row logits as [S,L,V] FP16.\n"
        "  --eval-prefill-logits IN OUT Write row logits scored after the real chunked prefill path as [S,L,V] FP16\n"
        "                                (single-GPU Qwen4; unsupported shapes fail closed).\n"
        "  --eval-prefill-split P       With --eval-seq-logits: prefill [0,P), score [P,L) as [S,L-P,V] FP16.\n"
        "  --moe-cache-slots N|auto|off  Qwen4 MoE / Gemma-4-26B-A4B: keep N routed experts per layer-equivalent on the GPU and the rest\n"
        "                                in pinned host RAM or checkpoint-backed tiers (LRU, bit-exact). auto sizes N from free VRAM and keeps\n"
        "                                every expert resident when all fit. Qwen4 global/rrip accepts 5..512, per-layer 64..512; Gemma-4 accepts\n"
        "                                16..128. Single card. Env: XE_MOE_CACHE_SLOTS. Default off.\n"
        "  --moe-cache-policy global|per-layer|rrip   Qwen4: global (default) decode evicts the least recently used expert of ANY layer;\n"
        "                                per-layer: every layer keeps its own N slots; rrip: RRIP-FP M=5 frequency-priority replacement\n"
        "                                over the global pool. Prefill is per-layer in all three. Env: XE_MOE_CACHE_POLICY.\n"
        "  --moe-host-gb GiB|auto        Qwen4 MoE only: pinned host RAM for the routed experts (with --moe-cache-slots). auto (default):\n"
        "                                the full set when MemAvailable covers it plus 4 GiB, else all the RAM that is free. A value below the\n"
        "                                routed size caps tier 2; the rest is read from the checkpoint on a miss (O_DIRECT where the disk allows it;\n"
        "                                bit-exact). Needs room for 320 experts. Env: XE_MOE_HOST_GB.\n"
        "  --moe-kv-lend 0|1             Qwen4 MoE only, with --moe-cache-slots and --kv-unified: lend unmapped unified-KV pages to extra\n"
        "                                expert slots while contexts are short, and take them back (drain, evict, unmap) before KV needs them.\n"
        "                                A reserve of 1/16 of the pool is never lent. One residency class only. Bit-exact. Env: XE_MOE_KV_LEND.\n"
        "  --moe-hot-profile PATH        Qwen4 MoE only, with --moe-cache-slots: persistent hot-expert ranking (XEH1, CRC32C, bound to the model\n"
        "                                and layer range; a mismatch fails closed). Fills VRAM slots hottest-first at start, pre-stages the next\n"
        "                                ranks into tier-2 host RAM, saves atomically on shutdown and every 300 s. Env: XE_MOE_HOT_PROFILE.\n"
        "  --prefix-cache-nvme-dir DIR   Qwen4 MoE only: opt-in Tier-3 NVMe prefix-cache spillover directory (XEP3 v1, O_DIRECT with buffered\n"
        "                                fallback, CRC32C fail-closed reload). Cold snapshots evicted from Tier-2 RAM spill here at zero RAM\n"
        "                                cost. Default OFF (zero disk I/O, zero threads). Env: XE_PREFIX_CACHE_NVME_DIR.\n"
        "  --prefix-cache-nvme-gb N      Max disk quota in GiB for Tier-3 NVMe prefix cache (1..4096, default 32). Env: XE_PREFIX_CACHE_NVME_GB.\n"
        "  --pp N|auto                   Qwen4 MoE only: pipeline parallelism, N stages on N GPUs (--devices csv|all, default 0..N-1). Stage s runs a\n"
        "                                layer range and passes the 4H hyper-connection state to stage s+1 (P2P copy, pinned-host fallback). Gives\n"
        "                                capacity, not speed: stages run one after another. Output is bit-identical to --pp 1. Works with resident\n"
        "                                weights, --moe-cache-slots (per stage), --kv-quant int8|int4, the prefix cache and --max-concurrent. Rejects --tp > 1,\n"
        "                                --loop, --dflash and --mtp-k > 0. Default split balances resident bytes (non-expert bytes with the cache on).\n"
        "  --pp-split a[,b..]            First layer of stages 1..N-1 (N-1 increasing indices) instead of the balanced split.\n"
        "  --pp auto                     Zero-config topology for Qwen4 MoE, picked from each GPU's real VRAM (the candidates are --devices, default\n"
        "                                all visible GPUs): pp 1 when the model fits one GPU; else the fewest GPUs that hold it resident, split in\n"
        "                                proportion to usable VRAM (a 30.3 GiB and a 22.5 GiB card get 57 : 43); else every candidate GPU runs a\n"
        "                                stage and --moe-cache-slots auto turns on (--moe-cache-slots off forbids that and fails closed). An explicit\n"
        "                                --moe-cache-slots keeps your setting. Prints one 'topology' line. Ignores --device. Rejects --pp-split, --tp > 1, --loop.\n"
        "  --devices csv|all             GPUs for --tp / --pp. all = every visible GPU (0..n-1). `--devices all` alone means --pp auto.\n"
        "  --tp-ratio A:B|auto           Qwen4 MoE --tp 2: rank0:rank1 share of each split dimension (128-aligned). Only 1:1 (the default)\n"
        "                                runs today; other ratios and auto fail closed before model load until per-rank sharding lands.\n"
        "  --tp-collective-dtype bf16|int8  Qwen4 MoE --tp 2: dtype of prefill (M > 32 rows) all-reduce and SP RS/AG collectives. int8 sends\n"
        "                                per-128-block INT8 + FP32 scales (~1.94x fewer bytes) and is approximate; decode and speculative verify\n"
        "                                (M <= 32) always stay exact BF16. Default bf16. Env alias when the flag is absent: XE_TP_PREFILL_INT8=0|1.\n\n"
        "Supported models (fail-closed DNR-014):\n"
        "  - Qwen3.5 / Qwen3.8 Hybrid (XeBit4, XeBit3.6m, XeBit3) + optional --dflash2\n"
        "  - Inkling-2-Mini (native NVFP4 / MXFP8) + built-in --dspark 1..7\n"
        "  - Gemma-4-26B-A4B / dense Gemma-4-12B (XeBit4) + optional --suffix-draft 1..7\n"
        "    or DFlash block drafting on dense Gemma-4 --dflash <z-lab/gemma4-12B-it-DFlash dir> --dflash-k 1..7\n"
        "  - Qwen4-35B-A3B MoE (XeBit4, XeBit3.6m, XeBit3) + host N-gram (--ngram-table) + built-in --mtp-k 0..7\n"
        "    or DFlash-2 block drafting --dflash <RadixArk/Qwen4-35B-A3B-Dflash2 dir> --dflash-k 1..7 (TP=1 and TP=2)\n"
        "  - Gemma-4-E4B-it (XeBit4) + optional --mtp-model <E4B Assistant directory> --mtp-k 1..7\n"
        "  - Nanbeige4.3-33B / Llama dense (XeBit4) + optional --suffix-draft 1..7\n");
}

static int run_main(int argc, char** original_argv) {
    if (argc >= 2) {
        const std::string cmd = original_argv[1];
        if (cmd == "inspect") return xe2::run_checkpoint_inspect(argc, original_argv);
        if (cmd == "quickstart") {
            auto probe_quickstart = []() -> std::vector<xe2::quickstart::DetectedGpu> {
                std::vector<xe2::quickstart::DetectedGpu> out;
                for (const auto& d : xe2::L0Runtime::probe_devices()) {
                    out.push_back(xe2::quickstart::DetectedGpu{d.name, d.vram_bytes, d.device_id, d.arch_tag});
                }
                return out;
            };
            return xe2::quickstart::run_quickstart_subcommand(argc, original_argv, probe_quickstart);
        }
        auto probe_gpus = []() -> std::vector<xe2::agent::GpuInfo> {
            std::vector<xe2::agent::GpuInfo> out;
            for (const auto& d : xe2::L0Runtime::probe_devices()) {
                out.push_back(xe2::agent::GpuInfo{d.name, d.vram_bytes});
            }
            return out;
        };
        if (cmd == "agent" || cmd == "launch") return xe2::agent::run_agent_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "env") return xe2::agent::run_env_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "stop") return xe2::agent::run_stop_subcommand(argc, original_argv);
        if (cmd == "addon" || cmd == "addons") return xe2::addons::run_addon_subcommand(argc, original_argv);
    }
    const auto argv = xe2::merge_cli_config(argc, original_argv);
    argc = (int)argv.size();
    std::string model_dir;
    std::string kernel_dir;
    std::string kv_dtype_str = "bf16";
    std::string kv_quant_str = "bf16";
    std::string prompt_csv;
    std::string prompt_file;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string dump_logits_path;
    std::string eval_seq_in;
    std::string eval_seq_out;
    std::string eval_prefill_in;
    std::string eval_prefill_out;
    int eval_prefill_split = 0;
    bool eval_prefill_split_set = false;
    std::string dflash2_dir;
    std::string dflash2_lmhead_path;
    bool want_dflash = false;
    std::string dflash_dir; // Qwen4 DFlash-2 drafter (--dflash [DIR] / --dflash-model)
    bool want_loop = false;
    std::string loop_dir;   // Looped-Qwen4-35B-A3B adapter dir (--loop [DIR])
    int loop_depth = 0;     // --loop-depth {1,2,3} (defaults to bundle num_passes or 3 when --loop is set)
    std::string vision_path; // --vision [<file_or_dir>] (Qwen4 Vision ViT weights)
    bool want_vision = false;
    bool no_vision = false;  // --no-vision (explicitly disable vision to save ~1.0 GiB VRAM)
    std::string vision_residency_arg; // --vision-residency <vram|ram>; XE_VISION_RESIDENCY when the flag is absent
    bool vision_residency_flag = false;
    std::vector<std::string> cli_image_paths; // --image <path> for CLI multimodal chat
    std::string verify_vision_png;
    std::string verify_vision_ref;
    std::string dflash_vocab_map; // Qwen4 DFlash-2 compact draft head: raw int32 path, "auto", or "" (sidecar)
    int dflash_k = 7;
    bool set_dflash_k = false;
    std::string ngram_table_path;
    int mtp_k = 0;
    std::string mtp_model_dir;
    std::string served_model_name;
    std::string host = "127.0.0.1";
    std::string cors_origin;
    std::string api_key;
    bool api_key_flag = false;
    double idle_exit_seconds = 0.0;
    bool explicit_kernels = false;
    int port = 8000;
    int device_idx = 0;
    int tp_size = 1;
    int pp_size = 1;            // --pp N: pipeline stages, one per GPU
    bool pp_set = false;        // --pp was given
    bool pp_auto = false;       // --pp auto (or --devices all without --pp/--tp): the planner picks pp, the split and the expert cache
    std::string pp_split_arg;   // --pp-split a[,b..]: first layer of stages 1..pp-1; empty = balance resident bytes
    std::optional<xe2::TpRatio> tp_ratio;   // --tp-ratio A:B|auto
    std::optional<std::string> tp_collective_dtype_arg; // --tp-collective-dtype bf16|int8
    int max_concurrent = 1;
    int decode_steps_per_prefill = 1;
    std::optional<int> prefill_layer_slice_arg; // --prefill-layer-slice N (0 = off, 1..num_layers up to 64); env XE_PREFILL_LAYER_SLICE
    int max_body_mb = 64;
    xe2::responses::HistoryLimits response_history;
    size_t vision_image_cache_bytes = xe2::Qwen4ImageCache::default_capacity_bytes;
    size_t history_ttl_seconds = static_cast<size_t>(response_history.ttl.count());
    struct ResponseLimitOption {
        std::string_view flag;
        const char* environment;
        size_t& value;
        size_t unit;
        long long maximum;
        bool from_cli = false;
    };
    constexpr size_t mib = 1ULL << 20;
    constexpr long long max_mib = 1048576;
    ResponseLimitOption response_limits[] = {
        {"--response-history-mb", "XE_SERVE_RESPONSE_HISTORY_MB", response_history.bytes, mib, max_mib},
        {"--response-history-max-responses", "XE_SERVE_RESPONSE_HISTORY_MAX_RESPONSES", response_history.responses, 1, 16384},
        {"--response-history-max-expanded-mb", "XE_SERVE_RESPONSE_HISTORY_MAX_EXPANDED_MB",
         response_history.expanded_bytes, mib, max_mib},
        {"--response-history-in-flight-mb", "XE_SERVE_RESPONSE_HISTORY_IN_FLIGHT_MB",
         response_history.in_flight_bytes, mib, max_mib},
        {"--response-history-ttl", "XE_SERVE_RESPONSE_HISTORY_TTL", history_ttl_seconds, 1, 31536000},
        {"--vision-image-cache-mb", "XE_SERVE_VISION_IMAGE_CACHE_MB", vision_image_cache_bytes, mib, max_mib},
    };
    auto sse_keep_alive_interval = HttpServerConfig{}.sse_keep_alive_interval;
    double header_timeout_s = HttpServerConfig{}.header_timeout_seconds;
    double keep_alive_timeout_s = HttpServerConfig{}.keep_alive_idle_seconds;
    double request_timeout_s = HttpServerConfig{}.request_timeout_seconds;
    std::string devices_csv;
    int max_seq = 32768;
    int max_tokens = 128;
    int suffix_k = 0;
    int dspark_k = 0;
    int draft_k = 7;
    bool set_draft_k = false;
    int bench_depth = 0;
    int prefill_chunk = 0;
    std::string moe_cache_arg; // --moe-cache-slots <N|auto|off>; XE_MOE_CACHE_SLOTS when the flag is absent
    std::string moe_policy_arg; // --moe-cache-policy <global|per-layer|rrip>; XE_MOE_CACHE_POLICY when the flag is absent
    std::string moe_host_arg;   // --moe-host-gb <GiB|auto>; XE_MOE_HOST_GB when the flag is absent
    std::optional<std::string> moe_kv_lend_arg;     // --moe-kv-lend <0|1>; XE_MOE_KV_LEND when the flag is absent
    std::optional<std::string> moe_hot_profile_arg; // --moe-hot-profile <path>; XE_MOE_HOT_PROFILE when the flag is absent
    bool serve_mode = false;
    bool repl_mode = false;
    bool no_graph = false;
    bool verify_w4a8 = false;
    bool dpas_m1 = false;
    bool force_spirv = false;
    bool stop_on_eos = false;
    bool force_greedy = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    int thinking_token_budget = -1;
    bool prefix_cache_enabled = true;
    bool prefix_cache_asked = false;  // --prefix-cache given (and not undone by a later --no-prefix-cache)
    bool check_updates = true;
    int64_t prefix_cache_mb = -1; // -1 => auto (min(4096 MiB, 25% MemAvailable) when >= 8 GiB free, else 0); N => min(N MiB, 25% MemAvailable)
    bool prefix_cache_nvme_dir_set = false;
    std::string prefix_cache_nvme_dir_arg;
    bool prefix_cache_nvme_gb_set = false;
    std::string prefix_cache_nvme_gb_arg;
    int kv_unified_flag = -1;     // -1 => auto (single GPU: ON unless --loop; --tp/--pp: ON when max_concurrent > 1); 0 => off; 1 => on
    bool kv_quant_explicit = false; // --kv-quant given: never auto-switch the KV dtype
    int64_t kv_pool_mb = 0;       // --kv-pool-mb <MiB> (0 => auto from free VRAM)
    std::string vram_reserve_arg; // --vram-reserve-mb <MiB>; XE_VRAM_RESERVE_MB when the flag is absent
    bool set_temp = false, set_top_p = false, set_top_k = false;
    float cli_temp = 0.0f, cli_top_p = 1.0f;
    int cli_top_k = 0;
    uint64_t seed = 42;
    xe2::SamplingParams cli_sampling;

    auto parse_int = [](const std::string& flag, const std::string& s) -> int {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto parse_u64 = [](const std::string& flag, const std::string& s) -> uint64_t {
        size_t idx = 0;
        uint64_t v = std::stoull(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
        return v;
    };
    auto parse_f32 = [](const std::string& flag, const std::string& s) -> float {
        size_t idx = 0;
        float v = std::stof(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid float for " + flag + ": " + s);
        if (!std::isfinite(v)) throw std::runtime_error(flag + " must be a finite number (got " + s + ")");
        return v;
    };
    auto parse_f64 = [](const std::string& flag, const std::string& s) -> double {
        size_t idx = 0;
        double v = 0.0;
        try {
            v = std::stod(s, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid number for " + flag + ": " + s);
        }
        if (idx != s.size()) throw std::runtime_error("Invalid number for " + flag + ": " + s);
        if (!std::isfinite(v)) throw std::runtime_error(flag + " must be a finite number (got " + s + ")");
        return v;
    };
    auto parse_i64 = [](const std::string& flag, const std::string& s) -> long long {
        size_t idx = 0;
        long long v = 0;
        try {
            v = std::stoll(s, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        }
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto next_val = [&](const std::string& flag, int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version" || a == "-V") {
            // One line, stable token order; "xe-serve <semver>" stays the leading prefix for older scripts.
            std::printf("xe-serve %s (commit %s, kernel-pack %s/sha256 %.8s, pack-schema %d, api %s, features: %s)\n",
                        XE_SERVE_VERSION, XE_SERVE_BUILD_COMMIT, XE_SERVE_KERNEL_PACK_VERSION,
                        XE_SERVE_KERNEL_PACK_SHA256, XE_SERVE_KERNEL_PACK_SCHEMA, XE_SERVE_API_VERSION,
                        XE_SERVE_FEATURES);
            return 0;
        }
        else if (a == "--list-devices") { xe2::L0Runtime::list_devices(); return 0; }
        else if (a == "--cors-origin") cors_origin = next_val(a, i);
        else if (a == "--api-key") { api_key = next_val(a, i); api_key_flag = true; }
        else if (a == "--idle-exit") {
            std::string derr;
            if (!xe2::proto::parse_duration_seconds(next_val(a, i), idle_exit_seconds, derr)) {
                throw std::runtime_error("--idle-exit: " + derr);
            }
        }
        else if (a == "serve" && i == 1) serve_mode = true;
        else if ((a == "repl" && i == 1) || a == "--repl") repl_mode = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host") host = next_val(a, i);
        else if (a == "--port") port = parse_int(a, next_val(a, i));
        else if (a == "--served-model-name") served_model_name = next_val(a, i);
        else if (a == "--model") model_dir = next_val(a, i);
        else if (a == "--kernels") { kernel_dir = next_val(a, i); explicit_kernels = true; }
        else if (a == "--device") device_idx = parse_int(a, next_val(a, i));
        else if (a == "--tp") tp_size = parse_int(a, next_val(a, i));
        else if (a == "--tp-ratio") tp_ratio = xe2::q4_parse_tp_ratio(next_val(a, i));
        else if (a == "--tp-collective-dtype") tp_collective_dtype_arg = next_val(a, i);
        else if (a == "--pp") {
            const std::string v = next_val(a, i);
            if (v == "auto") { pp_auto = true; pp_set = true; }
            else { pp_size = parse_int(a, v); pp_auto = false; pp_set = true; }
        }
        else if (a == "--pp-split") pp_split_arg = next_val(a, i);
        else if (a == "--devices") devices_csv = next_val(a, i);
        else if (a == "--max-concurrent") max_concurrent = parse_int(a, next_val(a, i));
        else if (a == "--kv-unified") kv_unified_flag = 1;
        else if (a == "--no-kv-unified") kv_unified_flag = 0;
        else if (a == "--kv-pool-mb") {
            const int mb = parse_int(a, next_val(a, i));
            if (mb < 0) throw std::runtime_error("--kv-pool-mb must be >= 0 (0 = auto; got " + std::to_string(mb) + ")");
            kv_pool_mb = mb;
            if (kv_pool_mb > 0 && kv_unified_flag < 0) kv_unified_flag = 1;
        }
        else if (a == "--decode-steps-per-prefill") decode_steps_per_prefill = parse_int(a, next_val(a, i));
        else if (a == "--prefill-layer-slice") prefill_layer_slice_arg = parse_int(a, next_val(a, i));
        else if (a == "--max-body-mb") {
            const int mb = parse_int(a, next_val(a, i));
            if (mb < 1) throw std::runtime_error("--max-body-mb must be >= 1 (got " + std::to_string(mb) + ")");
            max_body_mb = mb;
        }
        else if (a == "--header-timeout" || a == "--keep-alive-timeout" || a == "--request-timeout") {
            // A socket that connects and stays silent holds one of the few HTTP workers until this runs out,
            // so "never" (0) is refused: the limit has to be finite.
            double& target = a == "--header-timeout" ? header_timeout_s
                           : a == "--keep-alive-timeout" ? keep_alive_timeout_s : request_timeout_s;
            std::string derr;
            if (!xe2::proto::parse_duration_seconds(next_val(a, i), target, derr)) throw std::runtime_error(a + ": " + derr);
            if (target <= 0.0) throw std::runtime_error(a + " must be greater than 0 (a finite limit is required)");
        }
        else if (a == "--sse-keep-alive-interval") {
            const int seconds = parse_int(a, next_val(a, i));
            if (seconds < 0) throw std::runtime_error("--sse-keep-alive-interval must be non-negative");
            sse_keep_alive_interval = std::chrono::seconds(seconds);
        }
        else if (a == "--max-seq") max_seq = parse_int(a, next_val(a, i));
        else if (a == "--max-tokens") max_tokens = parse_int(a, next_val(a, i));
        else if (a == "--suffix-draft") suffix_k = parse_int(a, next_val(a, i));
        else if (a == "--dspark") dspark_k = parse_int(a, next_val(a, i));
        else if (a == "--dflash2") dflash2_dir = next_val(a, i);
        else if (a == "--dflash2-lmhead") dflash2_lmhead_path = next_val(a, i);
        else if (a == "--dflash" || a == "--dflash-model") {
            want_dflash = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') dflash_dir = argv[++i];
        }
        else if (a == "--loop" || a == "--loop-adapter") {
            want_loop = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') loop_dir = argv[++i];
        }
        else if (a == "--loop-depth") loop_depth = parse_int(a, next_val(a, i));
        else if (a == "--vision") {
            want_vision = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') vision_path = argv[++i];
        }
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--vision-residency") { vision_residency_flag = true; vision_residency_arg = next_val(a, i); }
        else if (a == "--image") cli_image_paths.push_back(next_val(a, i));
        else if (a == "--verify-vision") {
            verify_vision_png = next_val(a, i);
            verify_vision_ref = next_val(a, i);
        }
        else if (a == "--dflash-k") { dflash_k = parse_int(a, next_val(a, i)); set_dflash_k = true; }
        else if (a == "--dflash-vocab-map") dflash_vocab_map = next_val(a, i);
        else if (a == "--draft-k") { draft_k = parse_int(a, next_val(a, i)); set_draft_k = true; }
        else if (a == "--ngram-table") ngram_table_path = next_val(a, i);
        else if (a == "--ngram-residency") xep::set_env("XE_NGRAM_RESIDENCY", next_val(a, i).c_str());
        else if (a == "--ngram-cache-mb") xep::set_env("XE_NGRAM_CACHE_MB", next_val(a, i).c_str());
        else if (a == "--mtp-k") mtp_k = parse_int(a, next_val(a, i));
        else if (a == "--mtp-model") mtp_model_dir = next_val(a, i);
        else if (a == "--mtp-weights") {
            std::string mp = next_val(a, i);
            xep::set_env("XE_MTP_WEIGHTS", mp.c_str());
        }
        else if (a == "--lora") {
            std::string lp = next_val(a, i);
            xep::set_env("XE_LORA", lp.c_str());
        }
        else if (a == "--lora-scale") xep::set_env("XE_LORA_SCALE", next_val(a, i).c_str());
        else if (a == "--verify-w4a8") verify_w4a8 = true;
        else if (a == "--dpas-m1") dpas_m1 = true;
        else if (a == "--bench-depth") bench_depth = parse_int(a, next_val(a, i));
        else if (a == "--prefill-chunk") prefill_chunk = parse_int(a, next_val(a, i));
        else if (a == "--moe-cache-slots") moe_cache_arg = next_val(a, i);
        else if (a == "--moe-cache-policy") moe_policy_arg = next_val(a, i);
        else if (a == "--moe-host-gb") moe_host_arg = next_val(a, i);
        else if (a == "--moe-kv-lend") moe_kv_lend_arg = next_val(a, i);
        else if (a == "--moe-hot-profile") moe_hot_profile_arg = next_val(a, i);
        else if (a == "--kv-dtype") kv_dtype_str = next_val(a, i);
        else if (a == "--kv-quant") { kv_quant_str = next_val(a, i); kv_quant_explicit = true; }
        else if (a == "--prompt-ids") prompt_csv = next_val(a, i);
        else if (a == "--prompt-file") prompt_file = next_val(a, i);
        else if (a == "--prompt") prompt_text = next_val(a, i);
        else if (a == "--chat") {
            if (i + 1 < argc && xe2::cli_chat_has_text(argv[i + 1])) chat_text = next_val(a, i);
            else repl_mode = true;
        }
        else if (a == "--system") system_text = next_val(a, i);
        else if (a == "--bf16-hc") xep::set_env("XE_BF16_HC", "1");
        else if (a == "--bf16-head") { xep::set_env("XE_BF16_LMH", "1"); xep::set_env("XE_BF16_HC", "1"); }
        else if (a == "--no-bf16-hc") xep::unset_env("XE_BF16_HC");
        else if (a == "--bf16-lmh" || a == "--no-int8-lm-head") { xep::set_env("XE_BF16_LMH", "1"); xep::unset_env("XE_INT8_LMH"); }
        else if (a == "--no-bf16-lmh") xep::unset_env("XE_BF16_LMH");
        else if (a == "--int8-lm-head") { xep::set_env("XE_INT8_LMH", "1"); xep::unset_env("XE_BF16_LMH"); }
        else if (a == "--no-mtp") xep::set_env("XE_NO_MTP", "1");
        else if (a == "--vram-cap") {
            // Strict: NaN used to pass `<= 0.0` and then vanish inside atof(), "8garbage" was accepted by
            // std::stod without a full-consumption check, and "1e400" threw out_of_range instead of a message.
            const double cap_gib = parse_f64(a, next_val(a, i));
            if (cap_gib <= 0.0) throw std::runtime_error("--vram-cap must be > 0 GiB");
            if (cap_gib > 1048576.0) throw std::runtime_error("--vram-cap must be <= 1048576 GiB");
            // Hand XE_VRAM_CAP_GIB a normalised form so the L0Runtime re-parse cannot differ from this one.
            char cap_txt[64];
            std::snprintf(cap_txt, sizeof(cap_txt), "%.6g", cap_gib);
            xep::set_env("XE_VRAM_CAP_GIB", cap_txt);
        }
        else if (a == "--vram-reserve-mb") vram_reserve_arg = next_val(a, i);
        else if (a == "--prefix-cache") { prefix_cache_enabled = true; prefix_cache_asked = true; if (prefix_cache_mb == 0) prefix_cache_mb = -1; }
        else if (a == "--update-check") check_updates = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--no-greedy") force_greedy = false;
        else if (a == "--no-prefix-cache") { prefix_cache_enabled = false; prefix_cache_asked = false; prefix_cache_mb = 0; }
        else if (a == "--no-update-check") { check_updates = false; }
        else if (a == "--prefix-cache-mb") {
            const long long mb = parse_i64(a, next_val(a, i));
            if (mb < 0 || mb > 262144) throw std::runtime_error("--prefix-cache-mb must be 0..262144");
            prefix_cache_mb = (int64_t)mb;
        }
        else if (a == "--prefix-cache-nvme-dir") {
            prefix_cache_nvme_dir_set = true;
            prefix_cache_nvme_dir_arg = next_val(a, i);
        }
        else if (a == "--prefix-cache-nvme-gb") {
            prefix_cache_nvme_gb_set = true;
            prefix_cache_nvme_gb_arg = next_val(a, i);
        }
        else if (a == "--no-think") { enable_thinking = false; default_reasoning_effort = ThinkEffort::Off; }
        else if (a == "--thinking-token-budget" && i + 1 < argc) {
            thinking_token_budget = parse_int(a, next_val(a, i));
            if (thinking_token_budget < -1) {
                std::fprintf(stderr, "Error: --thinking-token-budget must be >= -1 (got %d)\n", thinking_token_budget);
                return 1;
            }
            if (thinking_token_budget == 0) {
                enable_thinking = false;
                default_reasoning_effort = ThinkEffort::Off;
            }
        }
        else if (a == "--reasoning-effort" || a == "--thinking") {
            std::string val = next_val(a, i);
            if (!parse_think_effort_str(val, default_reasoning_effort)) {
                throw std::runtime_error("Invalid " + a + " '" + val + "' (expected off, low, medium, high, or xhigh)");
            }
            enable_thinking = (default_reasoning_effort != ThinkEffort::Off);
        }
        else if (a == "--dump-logits") dump_logits_path = next_val(a, i);
        else if (a == "--eval-seq-logits") {
            eval_seq_in = next_val(a, i);
            eval_seq_out = next_val(a, i);
        }
        else if (a == "--eval-prefill-logits") {
            eval_prefill_in = next_val(a, i);
            eval_prefill_out = next_val(a, i);
        }
        else if (a == "--eval-prefill-split") { eval_prefill_split = parse_int(a, next_val(a, i)); eval_prefill_split_set = true; }
        else if (a == "--temp") { cli_temp = parse_f32(a, next_val(a, i)); set_temp = true; }
        else if (a == "--top-p") { cli_top_p = parse_f32(a, next_val(a, i)); set_top_p = true; }
        else if (a == "--top-k") { cli_top_k = parse_int(a, next_val(a, i)); set_top_k = true; }
        else if (a == "--seed") seed = parse_u64(a, next_val(a, i));
        else if (a == "--greedy") force_greedy = true;
        else if (a == "--print-tokens") print_token_ids = true;
        else if (a == "--no-graph") { no_graph = true; setenv("XE_NO_GRAPH", "1", 1); }
        else if (a == "--force-spirv") force_spirv = true;
        else if (a == "--stop-on-eos") stop_on_eos = true;
        else if (auto limit = std::ranges::find(response_limits, a, &ResponseLimitOption::flag);
                 limit != std::end(response_limits)) {
            const auto arg = next_val(a, i);
            long long value = 0;
            const auto end = arg.data() + arg.size();
            const auto [last, ec] = std::from_chars(arg.data(), end, value);
            if (ec != std::errc{} || last != end || value < 0 || value > limit->maximum)
                throw std::runtime_error(a + " requires an integer in [0, " + std::to_string(limit->maximum) + "]");
            limit->value = static_cast<size_t>(value) * limit->unit;
            limit->from_cli = true;
        }
        else if (const auto* option = xe2::sampling_filter_for_flag(a)) {
            const float value = parse_f32(a, next_val(a, i));
            if (!option->accepts(value)) throw std::runtime_error(a + " must be in " + option->interval);
            cli_sampling.*option->field = value;
        }
        else throw std::runtime_error("Unknown CLI flag: " + a);
    }

    if (!eval_seq_in.empty() && !eval_prefill_in.empty()) {
        throw std::runtime_error("Cannot combine --eval-seq-logits with --eval-prefill-logits");
    }
    if (eval_prefill_split_set && eval_seq_in.empty()) {
        throw std::runtime_error("--eval-prefill-split requires --eval-seq-logits");
    }
    if (eval_prefill_split_set && eval_prefill_split <= 0) throw std::runtime_error("--eval-prefill-split must satisfy 0 < P < input L");

    for (auto& limit : response_limits) {
        if (!limit.from_cli) {
            limit.value = static_cast<size_t>(xe2::env_int(limit.environment, limit.value / limit.unit,
                                                           0, limit.maximum, xe2::EmptyIs::Error)) * limit.unit;
        }
    }
    response_history.ttl = std::chrono::seconds(history_ttl_seconds);
    if (repl_mode && serve_mode) throw std::invalid_argument("Cannot combine repl with serve");
    if (repl_mode) serve_mode = true;

    if (device_idx < 0) throw std::runtime_error("--device must be >= 0");
    // Validate the topology CSVs before any model or GPU work so a typo in --devices / --pp-split fails
    // immediately instead of after the checkpoint has been opened.
    if (!devices_csv.empty() && devices_csv != "all") (void)parse_csv_ints_named(devices_csv, "--devices");
    if (!pp_split_arg.empty()) (void)parse_csv_ints_named(pp_split_arg, "--pp-split");
    // API key (--api-key wins over XE_API_KEY). Fail closed: a key that is set but empty or malformed
    // must never start an unauthenticated server (e.g. XE_API_KEY=${UNSET_VAR} in a compose file).
    if (api_key_flag && !serve_mode) {
        std::fprintf(stderr, "Error: --api-key requires --serve / serve\n");
        return 1;
    }
    if (serve_mode) {
        const char* api_key_env = std::getenv("XE_API_KEY");
        const char* legacy_env = std::getenv("XE_SERVE_API_KEY");
        const char* env_src = nullptr;
        const char* env_val = nullptr;
        if (api_key_env != nullptr) { env_src = "XE_API_KEY"; env_val = api_key_env; }
        else if (legacy_env != nullptr) { env_src = "XE_SERVE_API_KEY"; env_val = legacy_env; }
        const bool api_key_set = api_key_flag || env_val != nullptr;
        if (!api_key_flag && env_val != nullptr) api_key = env_val;
        if (api_key_set) {
            const char* src = api_key_flag ? "--api-key" : env_src;
            if (api_key.empty()) {
                std::fprintf(stderr, "Error: %s is set but empty (refusing to serve without authentication; unset it to disable)\n", src);
                return 1;
            }
            for (unsigned char c : api_key) {
                if (c <= 0x20 || c == 0x7f) {
                    std::fprintf(stderr, "Error: %s must not contain whitespace or control characters\n", src);
                    return 1;
                }
            }
        }
    }
    if (max_seq <= 0) throw std::runtime_error("--max-seq must be > 0");
    if (max_tokens <= 0) throw std::runtime_error("--max-tokens must be > 0");
    if (port <= 0 || port > 65535) throw std::runtime_error("--port must be in 1..65535");
    if (suffix_k < 0) throw std::runtime_error("--suffix-draft must be >= 0");
    if (dspark_k < 0) throw std::runtime_error("--dspark must be >= 0");
    if (bench_depth < 0) throw std::runtime_error("--bench-depth must be >= 0");
    if (prefill_chunk < 0 || prefill_chunk > 8192) throw std::runtime_error("--prefill-chunk must be in 0..8192 (0 = auto)");
    const xe2::NvmePrefixCliOptions nvme_prefix_cli = xe2::resolve_nvme_prefix_cli(
        prefix_cache_enabled,
        prefix_cache_nvme_dir_set, prefix_cache_nvme_dir_arg,
        prefix_cache_nvme_gb_set, prefix_cache_nvme_gb_arg);
    if (nvme_prefix_cli.enabled) {
        xe2::verify_nvme_prefix_dir_writable(nvme_prefix_cli.dir);
    }
    {
        const char* reserve_env = std::getenv("XE_VRAM_RESERVE_MB");
        const bool use_env = vram_reserve_arg.empty() && reserve_env != nullptr;
        const std::string reserve_text = !vram_reserve_arg.empty() ? vram_reserve_arg
                                         : use_env ? std::string(reserve_env)
                                         : std::to_string(xe2::kVramReserveDefaultMb);
        const std::string reserve_source = !vram_reserve_arg.empty() ? "--vram-reserve-mb" : "XE_VRAM_RESERVE_MB";
        const uint64_t reserve_mb = xe2::parse_vram_reserve_mb(reserve_text, reserve_source);
        xe2::set_vram_reserve_bytes(reserve_mb << 20, !vram_reserve_arg.empty() || reserve_env != nullptr);
    }
    xe2::MoeCacheOptions moe_cache;
    {
        if (moe_cache_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_CACHE_SLOTS")) moe_cache_arg = env;
        }
        if (moe_policy_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_CACHE_POLICY")) moe_policy_arg = env;
        }
        if (moe_policy_arg.empty() || moe_policy_arg == "global") { moe_cache.global = true; moe_cache.rrip = false; }
        else if (moe_policy_arg == "per-layer") { moe_cache.global = false; moe_cache.rrip = false; }
        else if (moe_policy_arg == "rrip") { moe_cache.global = true; moe_cache.rrip = true; }
        else throw std::runtime_error("--moe-cache-policy must be global, per-layer, or rrip (got '" + moe_policy_arg + "')");
        if (moe_cache_arg == "auto") {
            moe_cache.enabled = true;
        } else if (!moe_cache_arg.empty() && moe_cache_arg != "off" && moe_cache_arg != "0") {
            size_t idx = 0;
            int n = 0;
            try { n = std::stoi(moe_cache_arg, &idx); } catch (...) { idx = 0; }
            if (idx != moe_cache_arg.size() || n < 5 || n > 512) {
                throw std::runtime_error("--moe-cache-slots must be auto, off, or an integer in 5..512 (got '" + moe_cache_arg + "')");
            }
            moe_cache.enabled = true;
            moe_cache.slots = n;
        }
        if (moe_host_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_HOST_GB")) moe_host_arg = env;
        }
        {
            const bool from_cli = moe_kv_lend_arg.has_value();
            const char* env = from_cli ? nullptr : std::getenv("XE_MOE_KV_LEND");
            moe_cache.kv_lend = xe2::parse_moe_kv_lend(from_cli ? moe_kv_lend_arg->c_str() : env, from_cli ? "--moe-kv-lend" : "XE_MOE_KV_LEND");
        }
        if (!moe_hot_profile_arg) {
            if (const char* env = std::getenv("XE_MOE_HOT_PROFILE")) moe_hot_profile_arg = env;
        }
        if (moe_hot_profile_arg) {
            if (moe_hot_profile_arg->empty()) throw std::runtime_error("--moe-hot-profile (XE_MOE_HOT_PROFILE) needs a file path");
            moe_cache.hot_profile = *moe_hot_profile_arg;
        }
        if (!moe_host_arg.empty() && moe_host_arg != "auto") {
            size_t idx = 0;
            double gb = 0.0;
            try { gb = std::stod(moe_host_arg, &idx); } catch (...) { idx = 0; }
            if (idx != moe_host_arg.size() || !std::isfinite(gb) || gb <= 0.0) {
                throw std::runtime_error("--moe-host-gb must be auto or a positive number of GiB (got '" + moe_host_arg + "')");
            }
            moe_cache.host_gb = gb;
        }
        if (moe_cache.enabled && tp_size > 1) {
            throw std::runtime_error("--moe-cache-slots supports --tp 1 only: the cache plans expert residency per card");
        }
        if (devices_csv == "all" && !pp_set && tp_size == 1) pp_auto = true;   // `--devices all` alone: use every GPU the model needs
        if (pp_auto && tp_size > 1) throw std::runtime_error("--pp auto cannot combine with --tp > 1: a pipeline stage is one GPU");
        if (pp_auto && want_loop) throw std::runtime_error("--pp auto cannot combine with --loop: the loop adapter needs one engine (use --pp 1)");
        if (pp_auto && !pp_split_arg.empty()) throw std::runtime_error("--pp-split needs --pp N with N >= 2 (--pp auto computes the split)");
        if (pp_size < 1 || pp_size > 8) throw std::runtime_error("--pp must be in 1..8 (got " + std::to_string(pp_size) + ")");
        if (pp_size > 1 && tp_size > 1) throw std::runtime_error("--pp > 1 cannot combine with --tp > 1: a pipeline stage is one GPU");
        if (pp_size > 1 && want_loop) throw std::runtime_error("--pp > 1 cannot combine with --loop: the loop adapter re-runs layers across the whole stack");
        if (pp_size == 1 && !pp_split_arg.empty()) throw std::runtime_error("--pp-split needs --pp N with N >= 2");
        if (moe_cache.enabled && want_loop) {
            throw std::runtime_error("--moe-cache-slots cannot combine with --loop: the loop adapter re-runs layers on the recorded graph path");
        }
    }
    if (mtp_k < 0 || mtp_k > 7) throw std::runtime_error("--mtp-k must be in 0..7");
    if (dflash_k < 1 || dflash_k > 15) throw std::runtime_error("--dflash-k must be in 1..15");
    if (set_dflash_k && !want_dflash) throw std::runtime_error("--dflash-k needs --dflash [drafter_dir]");
    if (loop_depth != 0 && (loop_depth < 1 || loop_depth > 3)) throw std::runtime_error("--loop-depth must be 1, 2, or 3");
    if (loop_depth > 1 && !want_loop) throw std::runtime_error("--loop-depth > 1 requires --loop [adapter_dir]");
    if (tp_size > 1 && want_loop && (loop_depth == 0 || loop_depth > 1) && max_concurrent > 1)
        throw std::runtime_error("--tp > 1 with --loop currently requires --max-concurrent 1");
    if (tp_ratio) xe2::q4_tp_ratio_check_supported(*tp_ratio, tp_size);
    const bool tp_prefill_int8 =
        xe2::q4_resolve_tp_collective_dtype(tp_collective_dtype_arg ? tp_collective_dtype_arg->c_str() : nullptr,
                                            std::getenv("XE_TP_PREFILL_INT8")) == xe2::Q4TpCollectiveDtype::Int8;
    if (tp_prefill_int8 && tp_size != 2)
        throw std::runtime_error("--tp-collective-dtype int8 (or XE_TP_PREFILL_INT8=1) requires --tp 2 (got --tp " +
                                 std::to_string(tp_size) + ")");
    if ((want_vision || !vision_path.empty()) && no_vision) throw std::runtime_error("--vision and --no-vision cannot both be specified");
    if (!verify_vision_png.empty()) {
        kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
        std::string vpath = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
        if (vpath.empty()) throw std::runtime_error("--verify-vision requires --vision <path> or vision weights inside --model");
        // --verify-vision is the Qwen4 vision tower by definition, so the checkpoint checks of the resolver are met.
        const xe2::VisionResidencyInput residency_in{vision_residency_flag, vision_residency_arg,
                                                     std::getenv("XE_VISION_RESIDENCY"), no_vision, true, true, "qwen4"};
        return run_verify_vision_ref(device_idx, force_spirv, kernel_dir, vpath, model_dir,
                                     verify_vision_png, verify_vision_ref, xe2::resolve_vision_residency(residency_in));
    }
    if (!dflash_vocab_map.empty() && !want_dflash && dflash2_dir.empty()) {
        throw std::runtime_error("--dflash-vocab-map needs --dflash [drafter_dir] or --dflash2 <drafter_dir>");
    }
    if (max_concurrent < 1 || max_concurrent > 32)
        throw std::runtime_error("--max-concurrent must be in 1..32 (the Qwen4 slot pool holds at most 32 concurrent slots)");
    if (decode_steps_per_prefill < 1 || decode_steps_per_prefill > 64)
        throw std::runtime_error("--decode-steps-per-prefill must be in 1..64");
    if (decode_steps_per_prefill > 1 && max_concurrent < 2)
        throw std::runtime_error("--decode-steps-per-prefill needs --max-concurrent >= 2 (it orders prefill and decode "
                                 "of different slots); it would be silently ignored");
    const int prefill_layer_slice =
        xe2::q4_resolve_prefill_layer_slice(prefill_layer_slice_arg, std::getenv("XE_PREFILL_LAYER_SLICE"));
    // Fail closed at startup on invalid XE_STRUCTURED_SPEC (must be unset, "", "0", or "1").
    (void)xe2::structured_spec_env_enabled();
    if (serve_mode) xe2::check_for_updates_async(XE_SERVE_VERSION, check_updates);
    if (model_dir.empty()) { print_usage(); return 1; }

    kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
    std::string model_type = detect_model_type(model_dir);
    // A dense-MLP Qwen4 (no experts) runs on the same engine as the MoE.
    const bool qwen4_dense_type = (model_type == "qwen4" || model_type == "qwen4_text");
    const bool qwen4_moe_type = (model_type == "qwen4_moe" || model_type == "qwen4_moe_text" ||
                                 model_type == "qwen4_exp" || model_type == "qwen4_exp_text" || qwen4_dense_type);
    const bool qwen4_full_type = (model_type == "qwen4_moe" || model_type == "qwen4"); // --tp, --max-concurrent, --dflash
    // Vision residency. The flag is a request and fails closed when the checkpoint cannot honour it; the environment
    // alone is a default. Resolved once: the auto-sizers and both serving paths read it.
    const std::string vision_weights_path = (qwen4_moe_type && !no_vision)
        ? xe2::vision::discover_vision_weights_path(model_dir, vision_path) : std::string();
    const xe2::VisionWeightResidency vision_residency = xe2::resolve_vision_residency({
        vision_residency_flag, vision_residency_arg, std::getenv("XE_VISION_RESIDENCY"), no_vision,
        !vision_weights_path.empty(), qwen4_moe_type, model_type});
    uint64_t vision_reserve_bytes = 0; // VRAM the auto-sizers leave for the vision encoder
    if (!vision_weights_path.empty()) {
        xe2::Qwen4VisionConfig vision_cfg;
        xe2::vision::load_vision_config_from_dir(model_dir, vision_cfg);
        vision_reserve_bytes = xe2::vision::vision_vram_reserve_bytes(vision_cfg, vision_residency);
    }
    if (qwen4_moe_type && moe_cache.enabled && moe_cache.slots > 0) {
        const int n_min = moe_cache.global ? 5 : 64;
        if (moe_cache.slots < n_min || moe_cache.slots > 512) {
            throw std::runtime_error("--moe-cache-slots must be in " + std::to_string(n_min) +
                                     "..512 for Qwen4 --moe-cache-policy " + (moe_cache.rrip ? "rrip" : (moe_cache.global ? "global" : "per-layer")) +
                                     " (got " + std::to_string(moe_cache.slots) + ")");
        }
    }
    if (qwen4_moe_type && moe_cache.host_gb >= 0.0 && !moe_cache.enabled) {
        throw std::runtime_error("--moe-host-gb needs --moe-cache-slots <N|auto>: it sizes the host side of the expert cache");
    }
    if (moe_cache.kv_lend || !moe_cache.hot_profile.empty()) {
        if (!qwen4_moe_type) throw std::runtime_error("--moe-kv-lend and --moe-hot-profile are Qwen4 MoE only (got model_type=" + model_type + ")");
        if (!moe_cache.enabled) throw std::runtime_error("--moe-kv-lend and --moe-hot-profile need --moe-cache-slots <N|auto>: they size and fill the expert cache");
    }
    if (model_type == "gemma4") {
        if (!moe_policy_arg.empty() && (moe_policy_arg == "global" || moe_policy_arg == "rrip")) {
            throw std::runtime_error("--moe-cache-policy global/rrip is Qwen4 MoE only; Gemma-4 uses per-layer expert cache slots");
        }
        if (!moe_host_arg.empty() && moe_host_arg != "auto") {
            throw std::runtime_error("--moe-host-gb is Qwen4 MoE only; Gemma-4 does not use the Qwen4 host expert tier");
        }
    } else if (!qwen4_moe_type && moe_cache.host_gb >= 0.0) {
        throw std::runtime_error("--moe-host-gb is Qwen4 MoE only (got model_type=" + model_type + ")");
    }
    if (max_concurrent > 1 && !qwen4_full_type) {
        throw std::runtime_error("--max-concurrent > 1 is currently supported on qwen4_moe only (got model_type=" +
                                 model_type + "); it would be silently ignored");
    }
    if (max_concurrent > 8 && moe_cache.enabled) {
        throw std::runtime_error("--max-concurrent > 8 cannot combine with --moe-cache-slots (max 8 concurrent slots with MoE cache)");
    }
    xe2::q4_check_prefill_layer_slice_supported(prefill_layer_slice, tp_size, pp_size, pp_auto, want_loop, qwen4_full_type);
    const bool qwen3_hybrid_type = (model_type == "qwen3_5" || model_type == "qwen3_5_text");
    const bool llama_dense_type = (model_type == "llama" || model_type == "qwen3");
    const bool gemma4_chunk_type = (model_type == "gemma4" || model_type == "gemma4_text");
    // NemotronH runs on the serial single-GPU engine (src/nemotron_h_model.hpp); refuse what it does not implement.
    if (model_type == "nemotron_h") {
        xe2::NemotronHCliRequest r;
        r.serve = serve_mode;
        r.images = !cli_image_paths.empty();
        r.suffix_k = suffix_k;
        r.moe_cache = moe_cache.enabled;
        r.prefix_cache = xe2::nemotron_h_prefix_cache_requested(prefix_cache_asked, prefix_cache_mb);
        r.kv_dtype = kv_dtype_str;
        r.kv_quant = kv_quant_str;
        r.tp = tp_size;
        r.pp = pp_size;
        r.max_concurrent = max_concurrent;
        r.mtp_k = mtp_k;
        r.loop = want_loop;
        r.ngram_table = !ngram_table_path.empty();
        const char* lora = std::getenv("XE_LORA");
        r.lora = lora && *lora;
        r.eval_seq_logits = !eval_seq_in.empty();
        r.dflash = want_dflash;
        r.dflash_dir = !dflash_dir.empty();
        r.dflash_k = dflash_k;
        r.dflash_max_k = xe2::NemotronHDFlashDrafter::kMaxDraft;
        r.dflash_vocab_map = !dflash_vocab_map.empty();
        r.dflash2 = !dflash2_dir.empty();
        const std::string why = xe2::nemotron_h_cli_refusal(r);
        if (!why.empty()) throw std::runtime_error("nemotron_h: " + why + " (fail-closed)");
        // serve renders every chat request with the C++ copy of the checkpoint's template: refuse a different one.
        if (serve_mode || !chat_text.empty()) xe2::nemotron_h_check_chat_template(model_dir);
    }
    if (!qwen4_moe_type && !qwen3_hybrid_type && !gemma4_chunk_type && model_type != "nemotron_h" && prefill_chunk > 128) {
        // Gemma-4 validates the chunk in the engine (E4B up to 4096, the other Gemma-4 models 128).
        throw std::runtime_error("--prefill-chunk > 128 is only supported on qwen4_moe, qwen3_5, nemotron_h and Gemma-4 E4B");
    }
    xe2::Q4KvLayout kv_layout = xe2::q4_kv_layout_from_cli(kv_quant_str);
    const xe2::Q4KvQuant kv_quant = kv_layout.asymmetric() ? xe2::Q4KvQuant::Bf16 : kv_layout.k_quant;
    if (qwen3_hybrid_type && (kv_layout.asymmetric() || (kv_quant != xe2::Q4KvQuant::Bf16 && kv_quant != xe2::Q4KvQuant::Int8))) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is not supported on Qwen3.5/3.8 hybrid models (use int8 or bf16)");
    }
    if (llama_dense_type && (kv_layout.asymmetric() || (kv_quant != xe2::Q4KvQuant::Bf16 && kv_quant != xe2::Q4KvQuant::Int8))) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is not supported on Llama/Qwen dense models (use int8 or bf16)");
    }
    if ((kv_layout.asymmetric() || kv_quant != xe2::Q4KvQuant::Bf16) && !qwen4_moe_type && !qwen3_hybrid_type && !llama_dense_type) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is supported on Qwen4 MoE (int8, int4, manifold_2b..5b, k8v4), Qwen3.5/3.8 hybrid (int8) and Llama/Qwen dense (int8) only (got model_type=" + model_type + ")");
    }
    const xe2::Q3KvQuant q3_kv_quant = (kv_quant == xe2::Q4KvQuant::Int8) ? xe2::Q3KvQuant::Int8 : xe2::Q3KvQuant::Bf16;

    if (model_type == "inkling2_loop" && suffix_k > 13) {
        std::fprintf(stderr, "Inkling-2-Mini supports --suffix-draft <= 13 (got %d)\n", suffix_k);
        return 1;
    }
    if (model_type == "inkling2_loop" && dspark_k > 7) {
        std::fprintf(stderr, "Inkling-2-Mini DSpark supports --dspark 1..7 (got %d)\n", dspark_k);
        return 1;
    }
    if (model_type != "qwen3_5" && model_type != "qwen3_5_text" && !dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2 is currently supported on Qwen3.5/Qwen3.8 hybrid models (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (want_loop) {
        if (model_type != "qwen4_moe") {
            std::fprintf(stderr, "Error: --loop is supported on Qwen4 MoE only (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (loop_depth == 1) {
            std::printf("[loop] disabled (--loop-depth 1 control arm; base model only, no adapter loaded)\n");
            loop_dir.clear();
        } else {
            xe2::addons::LoopChoice lc = xe2::addons::resolve_loop(loop_dir, loop_depth, model_dir);
            loop_dir = lc.dir;
            loop_depth = lc.depth;
        }
    }
    const bool gemma4_type = (model_type == "gemma4" || model_type == "gemma4_text");
    const bool eval_logits_requested = !eval_seq_in.empty() || !eval_prefill_in.empty();
    const bool eval_logits_supported = qwen4_moe_type || qwen3_hybrid_type || gemma4_type;
    if (eval_logits_requested && !eval_logits_supported) {
        throw std::runtime_error("Fail-closed: --eval-seq-logits/--eval-prefill-logits are supported on Qwen4, Qwen3.5/3.8 hybrid, and Gemma-4 only (got model_type=" + model_type + ")");
    }
    if (want_dflash && qwen3_hybrid_type) {
        if (!dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash and --dflash2 cannot both be specified\n");
            return 1;
        }
        if (dflash_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash on Qwen3.5/Qwen3.8 needs the drafter directory path\n");
            return 1;
        }
        dflash2_dir = dflash_dir;
        dflash_dir.clear();
        want_dflash = false;
        if (set_dflash_k && !set_draft_k) draft_k = dflash_k;
    }
    if (!mtp_model_dir.empty()) {
        if (!gemma4_type) throw std::runtime_error("--mtp-model is only supported on Gemma-4 E4B");
        if (mtp_k > 0 && (want_dflash || suffix_k > 0)) {
            throw std::runtime_error("Gemma-4 E4B MTP cannot combine with --dflash or --suffix-draft");
        }
    } else if (gemma4_type && mtp_k > 0) {
        throw std::runtime_error("Gemma-4 MTP requires --mtp-model <E4B Assistant directory>");
    }
    if (want_dflash) {
        if (!qwen4_full_type && !gemma4_type && model_type != "nemotron_h") {
            std::fprintf(stderr, "Error: --dflash is for Qwen4 MoE, Qwen3.5/3.8 hybrid, dense Gemma-4 and NemotronH (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (gemma4_type && dflash_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash on Gemma-4 needs the drafter directory (e.g. z-lab/gemma4-12B-it-DFlash)\n");
            return 1;
        }
        if (gemma4_type && !dflash_vocab_map.empty()) {
            std::fprintf(stderr, "Error: --dflash-vocab-map is Qwen4/Qwen3.5-only\n");
            return 1;
        }
        if (gemma4_type && suffix_k > 0) {
            std::fprintf(stderr, "Error: --dflash and --suffix-draft are mutually exclusive\n");
            return 1;
        }
        if (gemma4_type) {
            const xe2::Gemma4Config gc = read_gemma4_config(model_dir);
            if (gc.enable_moe) {
                std::fprintf(stderr, "Error: --dflash on Gemma-4 needs a dense checkpoint (got %s); the MoE model has no DFlash drafter\n",
                             xe2::gemma4_model_label(gc).c_str());
                return 1;
            }
            if (moe_cache.enabled) {
                std::fprintf(stderr, "Error: --dflash on dense Gemma-4 cannot combine with --moe-cache-slots (MoE only)\n");
                return 1;
            }
            if (dflash_k > 7) {
                std::fprintf(stderr, "Error: --dflash on dense Gemma-4 supports --dflash-k in 1..7 (got %d)\n", dflash_k);
                return 1;
            }
        }
        if (dflash_dir.empty()) dflash_dir = xe2::addons::resolve_dir("dflash", model_dir);
        if (!gemma4_type && model_type != "nemotron_h") {
            // XE_DFLASH_COMPACT_V=0 is the full target head. Do not pick up a sidecar over that.
            // An explicit path or "auto" still loads the map (n_fixed 0 then keeps the whole file).
            const char* compact_env = std::getenv("XE_DFLASH_COMPACT_V");
            const bool allow_sidecar = !(compact_env && std::string(compact_env) == "0");
            const std::string spec = dflash_vocab_map;
            dflash_vocab_map = xe2::resolve_dflash_vocab_map(spec, dflash_dir, model_dir, allow_sidecar);
            if (dflash_vocab_map != spec) {
                std::printf("[dflash] vocab map %s -> %s\n",
                            spec.empty() ? "sidecar" : spec.c_str(), dflash_vocab_map.c_str());
            }
        }
        if (mtp_k > 0) {
            std::fprintf(stderr, "Error: --dflash and --mtp-k are mutually exclusive\n");
            return 1;
        }
        if (serve_mode && max_concurrent > 1 &&
            (max_concurrent > (moe_cache.enabled ? 2 : xe2::kSwarmMaxSlots) || tp_size != 1 || pp_size != 1 || !loop_dir.empty())) {
            std::fprintf(stderr, "Error: batched --dflash requires 2..%d slots on one GPU without --loop\n",
                         moe_cache.enabled ? 2 : xe2::kSwarmMaxSlots);
            return 1;
        }
    }
    if (model_type != "inkling2_loop" && dspark_k > 0) {
        std::fprintf(stderr, "Error: --dspark is only supported on Inkling-2-Mini (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    const char* lora_cli = std::getenv("XE_LORA");
    if (lora_cli && lora_cli[0] != '\0') {
        if (!qwen4_moe_type) {
            std::fprintf(stderr, "Error: --lora is only supported on Qwen4 MoE model types (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (tp_size > 1 || pp_size > 1) {
            std::fprintf(stderr, "Error: --lora is currently supported on a single GPU only (got --tp %d, --pp %d)\n", tp_size, pp_size);
            return 1;
        }
    }
    const char* mtp_weights_cli = std::getenv("XE_MTP_WEIGHTS");
    if (mtp_weights_cli && mtp_weights_cli[0] != '\0') {
        if (!qwen4_moe_type && !qwen3_hybrid_type) {
            std::fprintf(stderr, "Error: --mtp-weights is only supported on Qwen4 MoE and Qwen3.5/Qwen3.8 hybrid (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (xe2::env_flag_on("XE_NO_MTP")) {
            std::fprintf(stderr, "Error: --mtp-weights and --no-mtp cannot be combined\n");
            return 1;
        }
        if (!dflash_dir.empty() || !dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --mtp-weights and --dflash/--dflash2 cannot be combined\n");
            return 1;
        }
        if (pp_size > 1) {
            std::fprintf(stderr, "Error: --mtp-weights cannot combine with --pp > 1\n");
            return 1;
        }
    }
    if (qwen3_hybrid_type) {
        if (mtp_k < 0 || mtp_k > 7) {
            std::fprintf(stderr, "Error: --mtp-k must be in 0..7 on Qwen3.5/Qwen3.8 (got %d)\n", mtp_k);
            return 1;
        }
        if (mtp_k > 0 && !dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash/--dflash2 and --mtp-k are mutually exclusive\n");
            return 1;
        }
        if (mtp_k > 0 && suffix_k > 0) {
            std::fprintf(stderr, "Error: --mtp-k and --suffix-draft are mutually exclusive\n");
            return 1;
        }
        if (!dflash2_dir.empty() && !xe2::env_flag_on("XE_NO_MTP")) {
            xep::set_env("XE_NO_MTP", "1");
        }
        if (mtp_k == 0 && !(mtp_weights_cli && mtp_weights_cli[0] != '\0') && !xe2::env_flag_on("XE_NO_MTP")) {
            xep::set_env("XE_NO_MTP", "1");
        }
    }
    if (qwen4_moe_type && !dflash_dir.empty() && !xe2::env_flag_on("XE_NO_MTP")) {
        xep::set_env("XE_NO_MTP", "1");
    }
    if (qwen4_moe_type && suffix_k > 0) {
        if (dflash_dir.empty()) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE requires --dflash (hybrid DFlash-2 + Suffix extension)\n");
            return 1;
        }
        if (suffix_k > 15) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE must be in 0..15 (got %d)\n", suffix_k);
            return 1;
        }
        // The multi-slot scheduler drafts with DFlash-2 only; it has no suffix drafter.
        if (max_concurrent > 1) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE needs --max-concurrent 1 (the multi-slot scheduler has no suffix drafter)\n");
            return 1;
        }
    }
    const int suffix_cap = (qwen3_hybrid_type || qwen4_moe_type) ? xe2::kQ3MaxVerifyRows - 1 : 7;
    if (model_type != "inkling2_loop" && suffix_k > suffix_cap) {
        std::fprintf(stderr, "Model supports --suffix-draft <= %d (got %d)\n", suffix_cap, suffix_k);
        return 1;
    }
    const int q4_ext_k = (qwen4_moe_type && !dflash_dir.empty())
        ? std::min(15, (dflash_k > 7) ? std::max(dflash_k, suffix_k) : (dflash_k + suffix_k))
        : 0;
    const bool q4_enable_chain = (qwen4_moe_type && !dflash_dir.empty() && dflash_k > 7);
    if (!dflash2_lmhead_path.empty() && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2-lmhead requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (set_draft_k && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --draft-k requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (!dflash2_dir.empty() && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dflash2 and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (dspark_k > 0 && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dspark and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (draft_k < 1 || draft_k > xe2::kQ3MaxVerifyRows - 1) {
        std::fprintf(stderr, "Error: --draft-k must be in 1..%d (got %d)\n", xe2::kQ3MaxVerifyRows - 1, draft_k);
        return 1;
    }
    if (!dflash2_dir.empty()) {
        if (!fs::is_directory(dflash2_dir) || !fs::is_regular_file(fs::path(dflash2_dir) / "config.json")) {
            std::fprintf(stderr, "Error: --dflash2 directory does not exist or is missing config.json: %s\n", dflash2_dir.c_str());
            return 1;
        }
    }
    if (!dflash2_lmhead_path.empty() && !fs::is_regular_file(dflash2_lmhead_path)) {
        std::fprintf(stderr, "Error: --dflash2-lmhead file does not exist: %s\n", dflash2_lmhead_path.c_str());
        return 1;
    }
    if (serve_mode && (!chat_text.empty() || !prompt_text.empty() || !prompt_csv.empty() || !prompt_file.empty())) {
        std::fprintf(stderr, "Error: --serve / serve cannot be combined with CLI prompt flags (--chat, --prompt, --prompt-ids, --prompt-file)\n");
        return 1;
    }

    // Load native C++ tokenizer when needed (--serve, --chat, --prompt, or a budget: its reasoning tags)
    Tokenizer tok;
    const bool text_mode = !chat_text.empty() || !prompt_text.empty();
    if (serve_mode || text_mode || thinking_token_budget >= 0) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load(model_dir)) {
            std::fprintf(stderr, "Error: failed to load %s/tokenizer.json\n", model_dir.c_str());
            return 1;
        }
        auto tt1 = std::chrono::steady_clock::now();
        double tms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        std::printf("[tokenizer] Loaded %zu tokens in %.1f ms\n", tok.vocab_size(), tms);
    }

    std::vector<int> prompt;
    std::vector<RequestImage> cli_images;
    if (!serve_mode) {
        if (!chat_text.empty()) {
            std::vector<ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text, ""});
            ChatMessage umsg;
            umsg.role = "user";
            umsg.content = chat_text;
            if (!cli_image_paths.empty()) {
                xe2::Qwen4VisionConfig vcfg;
                xe2::vision::load_vision_config_from_dir(model_dir, vcfg);
                for (const auto& ipath : cli_image_paths) {
                    std::ifstream ifs(ipath, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open --image file: " + ipath);
                    RequestImage rimg;
                    rimg.bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0;
                    std::vector<uint8_t> rgb_tmp;
                    std::string ierr;
                    if (!xe2::vision::decode_image_rgb(rimg.bytes.data(), rimg.bytes.size(), src_w, src_h, rgb_tmp, ierr) ||
                        !xe2::vision::smart_resize(src_h, src_w, vcfg.patch_size * vcfg.spatial_merge_size,
                                                   vcfg.min_pixels, vcfg.max_pixels, dst_h, dst_w, ierr)) {
                        throw std::runtime_error("Invalid --image " + ipath + ": " + ierr);
                    }
                    rimg.grid_h = dst_h / vcfg.patch_size;
                    rimg.grid_w = dst_w / vcfg.patch_size;
                    rimg.num_tokens = (rimg.grid_h / vcfg.spatial_merge_size) * (rimg.grid_w / vcfg.spatial_merge_size);
                    rimg.content_hash = xe2::vision::hash_bytes_fnv1a64(rimg.bytes.data(), rimg.bytes.size());
                    umsg.parts.push_back({ChatContentPart::Kind::Image, "", rimg.num_tokens});
                    cli_images.push_back(std::move(rimg));
                }
                umsg.parts.push_back({ChatContentPart::Kind::Text, chat_text, 0});
            }
            msgs.push_back(std::move(umsg));
            ChatTemplateOptions copt;
            copt.add_generation_prompt = true;
            copt.enable_thinking = (model_type != "gemma4") ? enable_thinking : false;
            copt.effort = copt.enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            prompt = tok.encode_chat(model_type, msgs, copt);
            stop_on_eos = true;
        } else if (!prompt_text.empty()) {
            prompt = tok.encode(prompt_text, false);
        } else {
            if (!prompt_file.empty()) {
                std::ifstream pfs(prompt_file);
                if (!pfs) { std::fprintf(stderr, "Error: cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
                prompt_csv.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
            }
            prompt = prompt_csv.empty() ? std::vector<int>{2, 105, 2364, 107} : parse_csv_ints(prompt_csv);
        }
        if (prompt.empty()) { std::fprintf(stderr, "Error: prompt cannot be empty\n"); return 1; }
        if (bench_depth > 0) {
            std::vector<int> rep;
            rep.reserve(bench_depth);
            for (int i = 0; i < bench_depth; ++i) rep.push_back(prompt[i % prompt.size()]);
            prompt = std::move(rep);
        }
        if ((int)prompt.size() >= max_seq) {
            std::fprintf(stderr, "Error: prompt length %zu >= max_seq %d\n", prompt.size(), max_seq);
            return 1;
        }
    }

    xe2::SamplingParams sp = load_model_card_sampling(model_dir);
    const int model_card_top_k = sp.top_k;
    sp.seed = seed;
    xe2::copy_sampling_filters(cli_sampling, sp);
    if (force_greedy) { sp.temperature = 0.0f; sp.top_p = 1.0f; sp.top_k = 0; }
    else {
        if (set_temp) sp.temperature = cli_temp;
        if (set_top_p) sp.top_p = cli_top_p;
        if (set_top_k) sp.top_k = cli_top_k;
    }
    if (sp.temperature < 0.0f) throw std::runtime_error("--temp must be >= 0");
    if (sp.top_p <= 0.0f || sp.top_p > 1.0f) throw std::runtime_error("--top-p must be in (0, 1]");
    if (sp.top_k < 0) throw std::runtime_error("--top-k must be >= 0");
    if (!dflash_dir.empty() && xe2::dflash_sampled_needs_topk64(model_type, sp.temperature, sp.has_penalties(), sp.top_k)) {
        throw std::runtime_error("--dflash with sampled decoding (temperature " + std::to_string(sp.temperature) +
                                 ") needs --top-k 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use --greedy or set --top-k");
    }

    // EOS ids: generation_config.json, else config.json / tokenizer_config.json (src/eos_ids.hpp).
    // Fail closed when nothing names one: generating until EOS with another family's ids never stops.
    const xe2::EosIds eos_info = xe2::load_eos_ids(model_dir, model_type, [&](const std::string& t) -> int {
        return tok.is_loaded() ? (int)tok.token_to_id(t) : -1;
    });
    if (eos_info.ids.empty() && (serve_mode || stop_on_eos)) {
        std::fprintf(stderr,
                     "Error: no EOS token id found for %s (fail-closed). Add generation_config.json with \"eos_token_id\", "
                     "or \"eos_token_id\" to config.json, or \"eos_token\" to tokenizer_config.json.\n",
                     model_dir.c_str());
        return 1;
    }
    if (!eos_info.ids.empty() && eos_info.source != "generation_config.json") {
        std::string list;
        for (int id : eos_info.ids) list += (list.empty() ? "" : ", ") + std::to_string(id);
        std::fprintf(stderr, "[sampling] Notice: no eos_token_id in generation_config.json; using %s from %s.\n",
                     list.c_str(), eos_info.source.c_str());
    }
    auto eos_ids = eos_info.ids;

    const auto serve_or_repl = [&](HttpServerConfig cfg, const Tokenizer& tokenizer, GenerateFn generate) {
        cfg.response_history = response_history;
        cfg.vision_image_cache_bytes = vision_image_cache_bytes;
        if (repl_mode)
            return xe2::run_cli_repl(cfg, tokenizer, generate, system_text, max_tokens, std::cin, std::cout);
        return run_openai_http_server(cfg, tokenizer, std::move(generate));
    };

    // Helper for streaming text CLI output (--chat / --prompt)
    auto make_cli_io = [&](Tokenizer::StreamDecoder*& out_dec) -> SessionIO {
        SessionIO io;
        if (thinking_token_budget >= 0) {
            // --chat, --prompt and --prompt-ids alike: the state the final prompt ids leave the model in.
            xe2::ThinkingBudget tb;
            std::string err;
            if (!request_thinking_budget(tok, model_type, tok.prompt_reasoning(model_type, prompt), thinking_token_budget,
                                         /*path_enforces=*/true, tb, err))
                throw std::invalid_argument("--thinking-token-budget: " + err);
            if (tb.enabled()) io.thinking_budget = std::make_shared<xe2::ThinkingBudget>(tb);
        }
        if (text_mode && !print_token_ids) {
            io.print_tokens = false;
            out_dec = new Tokenizer::StreamDecoder(tok, /*skip_special=*/true);
            io.on_token = [out_dec](int32_t tid, const xe2::TokenLogprobInfo*) -> bool {
                std::string s = out_dec->push(tid);
                if (!s.empty()) {
                    std::fwrite(s.data(), 1, s.size(), stdout);
                    std::fflush(stdout);
                }
                return true;
            };
        }
        return io;
    };
    auto finish_cli_io = [&](Tokenizer::StreamDecoder* dec) {
        if (dec) {
            std::string tail = dec->finish();
            if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
            std::printf("\n");
            std::fflush(stdout);
            delete dec;
        }
    };

    // Serving body shared by the tensor-parallel and pipeline-parallel groups: both expose the surface the Qwen4
    // serving templates use (forward_batch, slots, prefix snapshots, logits readback).
    auto serve_qwen4_group = [&](auto& tp_engine, int chunk, const char* par_label, int par_size) -> int {
        using GroupT = std::remove_reference_t<decltype(tp_engine)>;
        if (no_graph) tp_engine.set_use_graph_replay(false);
        if (!loop_dir.empty() && loop_depth > 1) tp_engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        std::vector<uint64_t> drafter_vram_by_rank(tp_engine.l0s_.size(), 0ULL);
        if (!dflash_dir.empty()) {
            std::vector<uint64_t> before(tp_engine.l0s_.size(), 0ULL);
            for (size_t r = 0; r < tp_engine.l0s_.size(); ++r) {
                before[r] = tp_engine.l0s_[r]->alloc_device_bytes_.load(std::memory_order_relaxed);
            }
            if constexpr (std::is_same_v<GroupT, xe2::Qwen4TPGroup>) {
                // The group is passed so XE_DFLASH_TP=1 can split the drafter across its GPUs.
                dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(tp_engine, kernel_dir, dflash_dir, model_dir,
                                                                    dflash_vocab_map, nullptr, q4_enable_chain);
            } else {
                dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(*tp_engine.ranks_[0], kernel_dir, dflash_dir, model_dir,
                                                                    dflash_vocab_map, nullptr, q4_enable_chain);
            }
            for (size_t r = 0; r < tp_engine.l0s_.size(); ++r) {
                const uint64_t after = tp_engine.l0s_[r]->alloc_device_bytes_.load(std::memory_order_relaxed);
                drafter_vram_by_rank[r] = (after >= before[r]) ? (after - before[r]) : 0ULL;
            }
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        uint64_t vision_vram_bytes = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (want_vision && resolved_vis.empty()) {
                throw std::runtime_error("--vision requested but no qwen4_vision.safetensors found in --model or given path");
            }
            if (!resolved_vis.empty()) {
                uint64_t vram_before = tp_engine.l0s_[0]->alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(*tp_engine.l0s_[0], kernel_dir, resolved_vis, model_dir,
                                                                    vision_residency, vision_image_cache_bytes);
                if (vision_enc->cfg_.out_hidden_size != tp_engine.cfg_.hidden_size) {
                    throw std::runtime_error("Fail-closed: vision out_hidden_size (" + std::to_string(vision_enc->cfg_.out_hidden_size) +
                                             ") does not match decoder hidden_size (" + std::to_string(tp_engine.cfg_.hidden_size) + ")");
                }
                const uint64_t vram_after = tp_engine.l0s_[0]->alloc_device_bytes_.load(std::memory_order_relaxed);
                vision_vram_bytes = (vram_after >= vram_before) ? (vram_after - vram_before) : 0ULL;
                double wt_mib = (double)vision_vram_bytes / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                print_vision_enabled(*vision_enc, wt_mib, vision_reserve_bytes);
            }
        }
        auto emit_group_mem_summary = [&](uint64_t pc_bytes, uint64_t pc_nvme_bytes) {
            xe2::MemSummary ms;
            uint64_t moe_host_total = 0;
            for (size_t r = 0; r < tp_engine.ranks_.size(); ++r) {
                const uint64_t vis_b = (r == 0) ? vision_vram_bytes : 0ULL;
                ms.devices.push_back(tp_engine.ranks_[r]->vram_breakdown((int)r, vis_b, drafter_vram_by_rank[r]));
                moe_host_total += tp_engine.ranks_[r]->moe_pinned_bytes_;
            }
            ms.ram.available_bytes = xe2::read_host_mem_available_bytes();
            if (!tp_engine.ranks_.empty()) {
                ms.ram.ple_table_bytes = tp_engine.ranks_[0]->ngram_table_.table_bytes();
                ms.ram.ple_mode = tp_engine.ranks_[0]->ngram_table_.residency_mode_label();
                if (ms.ram.ple_mode == "nvme") {
                    ms.ram.ple_nvme_cache_bytes = (uint64_t)tp_engine.ranks_[0]->ngram_table_.cache_bytes();
                }
            }
            ms.ram.moe_host_bytes = moe_host_total;
            ms.ram.vision_ram_bytes = vision_enc ? vision_enc->host_weight_bytes() : 0ULL;
            ms.ram.prefix_cache_bytes = pc_bytes;
            ms.ram.prefix_nvme_quota_bytes = pc_nvme_bytes;
            xe2::print_mem_summary_stderr(ms);
        };
        if (eval_seq_in.empty() && eval_prefill_in.empty()) {
            const int wm = dflash ? (q4_ext_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
            tp_engine.warmup_graphs(wm, /*include_topk=*/true);
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(tp_engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
        if (!eval_prefill_in.empty()) throw std::runtime_error("Fail-closed: --eval-prefill-logits is not supported with --tp/--pp");
        if (serve_mode) {
            HttpServerConfig hcfg;
            hcfg.host = host; hcfg.port = port; hcfg.cors_origin = cors_origin;
            hcfg.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hcfg.model_family = model_type;
            hcfg.device_name = tp_engine.l0s_[0]->device_name_ + " x" + std::to_string(par_size) + " (" + par_label + "=" + std::to_string(par_size) + ")";
            double vram_tot = 0.0;
            for (const auto& l : tp_engine.l0s_) vram_tot += (double)l->alloc_device_bytes_ / 1073741824.0;
            hcfg.vram_gib = vram_tot;
            hcfg.vram_bytes = [&tp_engine] {
                uint64_t total = 0;
                for (const auto& l : tp_engine.l0s_) total += l->alloc_device_bytes_.load(std::memory_order_relaxed);
                return total;
            };
            hcfg.kv_pool_vram_bytes = [&tp_engine] {
                uint64_t total = 0;
                for (const auto& l : tp_engine.l0s_) total += l->vmem_physical_bytes();
                return total;
            };
            hcfg.max_seq = max_seq;
            hcfg.max_concurrent = max_concurrent;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.sse_keep_alive_interval = sse_keep_alive_interval;
            hcfg.header_timeout_seconds = header_timeout_s;
            hcfg.keep_alive_idle_seconds = keep_alive_timeout_s;
            hcfg.request_timeout_seconds = request_timeout_s;
            hcfg.default_sampling = sp;
            hcfg.model_card_top_k = model_card_top_k;
            hcfg.default_thinking = enable_thinking;
            hcfg.default_reasoning_effort = default_reasoning_effort;
            hcfg.default_thinking_token_budget = thinking_token_budget;
            hcfg.thinking_budget_enforced = true;
            hcfg.api_key = api_key;
            hcfg.idle_exit_seconds = idle_exit_seconds;
            hcfg.version = XE_SERVE_VERSION;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            std::shared_ptr<xe2::NvmePrefixStore> nvme_store;
            if (nvme_prefix_cli.enabled && prefix_cache.enabled() && prefix_cache.max_bytes() > 0) {
                xe2::NvmePrefixConfig ncfg;
                ncfg.dir = nvme_prefix_cli.dir;
                ncfg.max_bytes = nvme_prefix_cli.max_bytes();
                ncfg.kv_layout = kv_layout;
                ncfg.model_identity_hash = xe2::compute_q4_model_identity_hash(
                    model_dir, tp_engine.cfg_.num_layers, tp_engine.cfg_.hidden_size,
                    tp_engine.cfg_.num_kv_heads, tp_engine.cfg_.head_dim, tp_engine.cfg_.vocab_size,
                    tp_size, pp_size, tp_engine.ranks_[0]->has_loop_adapter() ? tp_engine.ranks_[0]->loop_depth() : 1,
                    std::string(par_label) + "=" + std::to_string(par_size));
                nvme_store = std::make_shared<xe2::NvmePrefixStore>(std::move(ncfg));
                prefix_cache.attach_tier3(nvme_store);
            }
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.prefix_cache_refusals = [&prefix_cache] { return prefix_cache.capture_refusal_stats(); };
            hcfg.vision = (vision_enc != nullptr);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = tp_engine.ranks_[0]->has_loop_adapter() ? tp_engine.ranks_[0]->loop_depth() : 1;
            if (tp_engine.ranks_[0]->has_loop_adapter()) {
                hcfg.loop_sha256 = tp_engine.ranks_[0]->loop_sha256();
                hcfg.loop_zero_gates = tp_engine.ranks_[0]->loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : "none");
            // A prompt the unified KV pool cannot hold is refused as HTTP 400 before any header is sent.
            hcfg.kv_pool_capacity_tokens = [&tp_engine] { return tp_engine.kv_unified() ? tp_engine.kv_pool_capacity_tokens() : 0; };
            hcfg.kv_pool_explain = [&tp_engine](int tokens) {
                return xe2::kv_admit_message(tp_engine.kv_pool_alone(tokens), tokens, tp_engine.kv_pool_capacity_tokens(),
                                             tp_engine.kv_pool_chunk_bytes());
            };
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_image_cache_stats = [vp] { return vp->image_cache_stats(); };
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            }
            std::string t3_note;
            if (nvme_store) {
                t3_note = " + nvme tier3=" + nvme_prefix_cli.dir + " (quota=" +
                          std::to_string(nvme_prefix_cli.max_gb) + " GiB, io=" +
                          xe2::nvme_io_mode_name(nvme_store->io_mode()) + ")";
            }
            std::printf("[prefix-cache] %s (live-slot reuse%s%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""),
                        t3_note.c_str());
            if (max_concurrent > 1) {
                Qwen4BatchScheduler<GroupT> sched(tp_engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                  &prefix_cache, vision_enc.get(), decode_steps_per_prefill);
                hcfg.kv_pool_exhausted = [&sched] { return sched.kv_pool_exhausted(); };
                emit_group_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                       nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL);
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                });
            }
            emit_group_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                   nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL);
            xe2::Q4LiveSlotState live_state;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                Qwen4PromptVision vision(vision_enc.get(), req.prompt_ids, req.images);
                run_qwen4_any(tp_engine, dflash.get(), dflash_k, suffix_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              &vision, req.system_prefix_tokens);
                return st;
            });
        }
        emit_group_mem_summary(0ULL, 0ULL);
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        Qwen4PromptVision vision(vision_enc.get(), prompt, cli_images);
        int rc = run_qwen4_any(tp_engine, dflash.get(), dflash_k, suffix_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, &vision);
        finish_cli_io(dec);
        return rc;
    };

    auto split_csv = [](const std::string& csv, const char* what) { return parse_csv_ints_named(csv, what); };
    auto join_csv = [](const std::vector<int>& v) {
        std::string out;
        for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
        return out;
    };
    // --devices all expands to every visible GPU; --pp auto asks the planner (src/qwen4_pp_split.hpp) for the topology.
    if (devices_csv == "all" || pp_auto) {
        std::vector<xe2::L0Runtime::GpuDeviceInfo> visible = xe2::L0Runtime::probe_devices();
        if (visible.empty()) throw std::runtime_error("--devices all / --pp auto found no Level Zero GPU (check /dev/dri/renderD* permissions)");
        {   // same simulated cap L0Runtime applies per device, parsed the same strict way
            const double cap_gib = xe2::env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
            if (cap_gib > 0.0)
                for (auto& d : visible) d.vram_bytes = std::min<uint64_t>(d.vram_bytes ? d.vram_bytes : UINT64_MAX, (uint64_t)(cap_gib * 1073741824.0));
        }
        std::vector<int> pool;
        if (devices_csv.empty() || devices_csv == "all") for (int r = 0; r < (int)visible.size(); ++r) pool.push_back(r);
        else pool = split_csv(devices_csv, "--devices");
        for (int d : pool)
            if (d < 0 || d >= (int)visible.size())
                throw std::runtime_error("--devices lists GPU " + std::to_string(d) + " but only " + std::to_string((int)visible.size()) + " are visible (0.." + std::to_string((int)visible.size() - 1) + ")");
        if (devices_csv == "all") devices_csv = join_csv(pool);
        if (pp_auto && !qwen4_moe_type) {
            std::fprintf(stderr, "[xe-serve] --pp auto: model_type=%s runs on one GPU (pipeline stages are Qwen4 MoE only)\n", model_type.c_str());
            pp_auto = false;
            pp_size = 1;
        } else if (pp_auto) {
            std::vector<xe2::PPDevice> cand;
            for (int d : pool) cand.push_back({d, visible[(size_t)d].vram_bytes});
            const xe2::PPCacheMode mode = (moe_cache_arg == "off" || moe_cache_arg == "0") ? xe2::PPCacheMode::Off
                                          : (moe_cache.enabled ? xe2::PPCacheMode::On : xe2::PPCacheMode::Auto);
            const xe2::PPCensus census = xe2::qwen4_pp_census(model_dir);
            const xe2::PPPlan plan = xe2::pp_auto_plan(census, cand, mode);
            pp_size = plan.pp();
            if (plan.moe_cache) moe_cache.enabled = true;   // slots stay auto (0) and --moe-host-gb stays auto unless the user set them
            if (pp_size == 1) device_idx = plan.devices[0];
            else {
                devices_csv = join_csv(plan.devices);
                pp_split_arg = join_csv(std::vector<int>(plan.bounds.begin() + 1, plan.bounds.end() - 1));
            }
            auto g = [](uint64_t b) { char t[32]; std::snprintf(t, sizeof(t), "%.1f", (double)b / 1073741824.0); return std::string(t); };
            std::string gpus, stages;
            for (size_t i = 0; i < pool.size(); ++i)
                gpus += (i ? ", " : "") + std::to_string(pool[i]) + ":" + g(visible[(size_t)pool[i]].vram_bytes) + " GiB " + visible[(size_t)pool[i]].arch_tag;
            for (int k = 0; k < plan.pp(); ++k)
                stages += (k ? " + " : "") + std::string("gpu") + std::to_string(plan.devices[(size_t)k]) + " layers [" + std::to_string(plan.bounds[(size_t)k]) + "," +
                          std::to_string(plan.bounds[(size_t)k + 1]) + ") " + g(plan.stage_bytes[(size_t)k]) + "/" + g(plan.stage_usable[(size_t)k]) + " GiB";
            const char* experts = plan.moe_cache ? (mode == xe2::PPCacheMode::On ? "experts: cached per --moe-cache-slots"
                                                                                 : "experts: streamed from host RAM (--moe-cache-slots auto, --moe-host-gb auto)")
                                                 : "experts: resident in VRAM";
            std::fprintf(stderr, "[xe-serve] topology (--pp auto): %zu GPU%s [%s] -> pp=%d | %s | %s\n", pool.size(), pool.size() == 1 ? "" : "s",
                         gpus.c_str(), pp_size, stages.c_str(), experts);
        }
    }

    if (kv_layout.asymmetric()) {
        xe2::q4_kv_layout_check_serve(kv_layout, {qwen4_moe_type, tp_size, pp_size, max_concurrent,
                                                  !no_vision && !xe2::vision::discover_vision_weights_path(model_dir, vision_path).empty()});
    }

    auto make_http_cfg_for = [&](const std::string& device_name, uint64_t alloc_bytes) -> HttpServerConfig {
        HttpServerConfig hc;
        hc.host = host;
        hc.port = port;
        hc.cors_origin = cors_origin;
        hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
        hc.model_family = model_type;
        hc.device_name = device_name;
        hc.vram_gib = (double)alloc_bytes / (1024.0 * 1024.0 * 1024.0);
        hc.max_seq = max_seq;
        hc.sse_keep_alive_interval = sse_keep_alive_interval;
        hc.header_timeout_seconds = header_timeout_s;
        hc.keep_alive_idle_seconds = keep_alive_timeout_s;
        hc.request_timeout_seconds = request_timeout_s;
        hc.default_sampling = sp;
        hc.model_card_top_k = model_card_top_k;
        hc.default_thinking = (model_type != "gemma4") ? enable_thinking : false;
        hc.default_reasoning_effort = hc.default_thinking ? default_reasoning_effort : ThinkEffort::Off;
        hc.default_thinking_token_budget = thinking_token_budget;
        hc.api_key = api_key;
        hc.idle_exit_seconds = idle_exit_seconds;
        hc.version = XE_SERVE_VERSION;
        return hc;
    };

    // Qwen3 hybrid sessions, shared by the single-GPU path and --tp 2 (rank 0 of the group drives its peer).
    auto run_qwen3 = [&](xe2::Qwen3HybridEngine& engine, const auto& http_cfg) -> int {
        const int chunk = engine.max_batch_;
        if (no_graph) engine.use_graph_replay_ = false;
        if (verify_w4a8 || dpas_m1) engine.set_gemm_numerics(verify_w4a8, dpas_m1);
        if (mtp_k > 0 && !engine.cfg_.has_mtp) {
            throw std::runtime_error("Fail-closed: --mtp-k > 0 requires native MTP weights in --model or --mtp-weights <file_or_dir>");
        }
        if (!dflash2_dir.empty()) {
            xe2::Qwen3DFlash2Drafter dflash2(engine, kernel_dir, dflash2_dir, dflash2_lmhead_path, dflash_vocab_map);
            if (set_draft_k && draft_k > dflash2.cfg_.block_size - 1) {
                throw std::runtime_error("--draft-k " + std::to_string(draft_k) + " exceeds this drafter's block_size - 1 = " +
                                         std::to_string(dflash2.cfg_.block_size - 1));
            }
            if (serve_mode) {
                auto hcfg = http_cfg();
                hcfg.prefix_cache = prefix_cache_enabled;
                hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
                hcfg.drafter = "dflash";
                hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
                SimpleLivePrefixState live_state;
                SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io = make_server_io(req, std::move(cb), st);
                    if (!xe2::structured_spec_allowed(io.structured) || req.sampling.reports_logprobs() || io.thinking_budget)
                        run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr, 0);
                    else
                        run_qwen3_dflash2_session(engine, dflash2, req.prompt_ids, chunk, req.max_tokens,
                                              draft_k, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = io.thinking_budget
                ? run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io)
                : run_qwen3_dflash2_session(engine, dflash2, prompt, chunk, max_tokens,
                                            draft_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            auto hcfg = http_cfg();
            hcfg.prefix_cache = prefix_cache_enabled;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.drafter = (mtp_k > 0) ? "mtp" : "none";
            hcfg.thinking_budget_enforced = true;
            SimpleLivePrefixState live_state;
            SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                         suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr, mtp_k);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens,
                                          suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io, nullptr, mtp_k);
        finish_cli_io(dec);
        return rc;
    };

    if (tp_size > 1) {
        if (!qwen4_full_type && !qwen3_hybrid_type) {
            std::fprintf(stderr, "Error: --tp > 1 is currently supported on qwen4_moe and qwen3_5 (got %s)\n", model_type.c_str());
            return 1;
        }
        if (qwen3_hybrid_type && (tp_ratio || tp_prefill_int8)) {
            std::fprintf(stderr, "Error: --tp-ratio and --tp-collective-dtype int8 support Qwen4 MoE only (got %s)\n", model_type.c_str());
            return 1;
        }
        if (qwen3_hybrid_type && tp_size != 2) {
            std::fprintf(stderr, "Error: --tp for qwen3_5 supports exactly 2 GPUs (got %d)\n", tp_size);
            return 1;
        }
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "%s supports --kv-dtype bf16 only\n", qwen3_hybrid_type ? "Qwen3Hybrid engine" : "Qwen4 MoE engine");
            return 1;
        }
        std::vector<int> dev_list;
        if (!devices_csv.empty()) {
            dev_list = parse_csv_ints_named(devices_csv, "--devices");
        } else {
            for (int r = 0; r < tp_size; ++r) dev_list.push_back(r);
        }
        if ((int)dev_list.size() != tp_size) {
            throw std::runtime_error("--devices count must match --tp " + std::to_string(tp_size));
        }
        if (qwen3_hybrid_type) {
            std::string q3_mtp_path = (mtp_weights_cli && mtp_weights_cli[0] != '\0') ? mtp_weights_cli : "";
            xe2::Qwen3HybridTPGroup group(dev_list, force_spirv, kernel_dir, model_dir, max_seq, prefill_chunk,
                                          q3_kv_quant, q3_mtp_path);
            return run_qwen3(group.leader(), [&]() {
                return make_http_cfg_for(group.leader_l0().device_name_ + " x" + std::to_string(tp_size) +
                                             " (TP=" + std::to_string(tp_size) + ")",
                                         group.alloc_device_bytes());
            });
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && max_concurrent > 1 && loop_depth <= 1);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        int req_decode_batch = std::max(8, max_concurrent);
        if (mtp_k > 0 && max_concurrent > 1) {
            req_decode_batch = std::max(req_decode_batch, std::min(xe2::kQ4ExactVerifyRows, max_concurrent * (mtp_k + 1)));
        }
        if (q4_ext_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_ext_k + 1));
        }
        req_decode_batch = std::clamp(req_decode_batch, 8, std::min(32, chunk));
        xe2::Qwen4TPGroup tp_engine(dev_list, force_spirv, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, kv_quant,
                                    kv_unified, kv_pool_bytes, req_decode_batch);
        tp_engine.set_tp_prefill_int8(tp_prefill_int8);
        if (tp_prefill_int8) {
            std::fprintf(stderr, "[Qwen4-TP2] prefill collectives (AR + SP RS/AG): INT8 per-128-block + FP32 scale for M > %d rows "
                                 "(approximate); decode / verify stay exact BF16\n", xe2::kQ4TpInt8MaxExactRows);
        }
        return serve_qwen4_group(tp_engine, chunk, "TP", tp_size);
    }

    if (pp_size > 1) {
        if (!qwen4_moe_type) {
            std::fprintf(stderr, "Error: --pp > 1 is currently supported on Qwen4 MoE model types (got %s)\n", model_type.c_str());
            return 1;
        }
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine supports --kv-dtype bf16 only\n");
            return 1;
        }
        if (!dflash_dir.empty()) throw std::runtime_error("--pp > 1 cannot combine with --dflash: speculative verify needs one engine");
        if (mtp_k > 0) throw std::runtime_error("--pp > 1 cannot combine with --mtp-k > 0: the MTP head needs the embedding and the last hidden state on one GPU");
        std::vector<int> dev_list;
        if (!devices_csv.empty()) dev_list = split_csv(devices_csv, "--devices");
        else for (int r = 0; r < pp_size; ++r) dev_list.push_back(r);
        if ((int)dev_list.size() != pp_size) throw std::runtime_error("--devices count must match --pp " + std::to_string(pp_size));
        const std::vector<int> pp_split = pp_split_arg.empty() ? std::vector<int>{} : split_csv(pp_split_arg, "--pp-split");
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && max_concurrent > 1 && !moe_cache.enabled);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        const int req_decode_batch = std::clamp(std::max(8, max_concurrent), 8, std::min(32, chunk));
        xe2::Qwen4PPGroup pp_engine(dev_list, force_spirv, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, kv_quant,
                                    pp_split, moe_cache, kv_unified, kv_pool_bytes, req_decode_batch);
        return serve_qwen4_group(pp_engine, chunk, "PP", pp_size);
    }

    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;

    auto make_http_cfg = [&]() -> HttpServerConfig {
        HttpServerConfig cfg = make_http_cfg_for(l0.device_name_, l0.alloc_device_bytes_);
        cfg.vram_bytes = [&l0] { return l0.alloc_device_bytes_.load(std::memory_order_relaxed); };
        cfg.kv_pool_vram_bytes = [&l0] { return l0.vmem_physical_bytes(); };
        return cfg;
    };

    if (model_type == "inkling2_loop") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Inkling-2-Mini supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 64;
        xe2::Inkling2Engine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;

        if (dspark_k > 0) {
            xe2::Inkling2DSparkDrafter dspark(engine, kernel_dir, model_dir);
            if (serve_mode) {
                auto hcfg = make_http_cfg();
                hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io = make_server_io(req, std::move(cb), st);
                    if (io.structured || req.sampling.reports_logprobs() || io.thinking_budget)
                        run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    else
                        run_inkling2_dspark_session(engine, dspark, req.prompt_ids, chunk, req.max_tokens,
                                                dspark_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = io.thinking_budget
                ? run_inkling2_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io)
                : run_inkling2_dspark_session(engine, dspark, prompt, chunk, max_tokens,
                                              dspark_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            auto hcfg = make_http_cfg();
            hcfg.thinking_budget_enforced = true;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                     suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_inkling2_session(engine, prompt, chunk, max_tokens,
                                      suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (qwen4_moe_type) {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        if (moe_cache.enabled && prefill_chunk == 0) {
            // Prefill scratch grows with the chunk; the cache wants the VRAM for expert slots instead.
            // Unset or 0 means no cap (as in L0Runtime), so only a real cap of at most 10 GiB shrinks the chunk.
            const double cap_gib = xe2::env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
            chunk = (cap_gib > 0.0 && cap_gib <= 10.0) ? 512 : 1024;
        }
        if (moe_cache.enabled) {
            // VRAM the slots must leave free for allocations made after the engine: Vision and the DFlash drafter.
            // vram keeps the historical 1 GiB for the resident weights; ram needs only one encode's transient.
            if (!vision_weights_path.empty()) moe_cache.reserve_bytes += vision_reserve_bytes;
            if (!dflash_dir.empty()) {
                std::error_code ec;
                uint64_t drafter_bytes = 0;
                for (const auto& de : std::filesystem::recursive_directory_iterator(dflash_dir, ec)) {
                    if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") drafter_bytes += de.file_size(ec);
                }
                moe_cache.reserve_bytes += drafter_bytes + (512ULL << 20);
            }
        }
        if (!kv_quant_explicit && kv_layout == xe2::Q4KvLayout::symmetric(xe2::Q4KvQuant::Bf16) && moe_cache.enabled && max_seq >= 32768 &&
            (model_type == "qwen4_moe" || model_type == "qwen4_moe_text")) {
            kv_layout = xe2::Q4KvLayout::symmetric(xe2::Q4KvQuant::Int8);
            std::fprintf(stderr, "[Qwen4] Auto-enabling --kv-quant int8 for low-VRAM MoE offload (pass --kv-quant bf16 to override)\n");
        }
        // Demand-paged KV maps VRAM only as a slot's context grows. Older drivers without virtual memory fall back to
        // static KV inside Qwen4Engine. The loop adapter keeps static KV.
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && loop_depth <= 1);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        const uint64_t kv_slot_bytes = qwen4_paged_kv_slot_bytes(model_dir, max_seq, kv_layout, !xe2::env_flag_on("XE_NO_MTP"));
        const uint64_t kv_all_slots = kv_slot_bytes * (uint64_t)std::max(1, max_concurrent);
        if (kv_unified && moe_cache.enabled) {
            // The expert cache must leave the KV pages free. Reserve what every slot maps at max_seq, but past one full
            // slot cap it at 2 GiB: with more slots the pool is shared and the scheduler evicts idle slots.
            const uint64_t kv_reserve = (kv_pool_bytes > 0) ? kv_pool_bytes
                                      : std::min(kv_all_slots, std::max<uint64_t>(kv_slot_bytes, 2ULL << 30));
            moe_cache.reserve_bytes += kv_reserve + (64ULL << 20);
            std::fprintf(stderr, "[Qwen4] Unified paged KV reserve for the MoE cache: %.1f MiB (%d slot(s) x %.1f MiB at max_seq %d, kv=%s)\n",
                         (double)kv_reserve / 1048576.0, std::max(1, max_concurrent), (double)kv_slot_bytes / 1048576.0,
                         max_seq, xe2::q4_kv_layout_name(kv_layout).c_str());
        }
        int req_decode_batch = std::max(8, max_concurrent);
        if (q4_ext_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_ext_k + 1));
        }
        // One DFlash-2 drafter block must fit one verify batch (a block_size 16 drafter loads with the default
        // --dflash-k), and the C = 1 locality ceiling may draft up to that block.
        const int df_block = dflash_dir.empty() ? 0 : xe2::peek_dflash2_block_size(dflash_dir);
        req_decode_batch = std::max(req_decode_batch, df_block);
        xe2::LocalityKPlan locality_k;
        if (!dflash_dir.empty()) {
            xe2::LocalityKInputs li;
            li.mode = xe2::locality_k_mode();
            li.expert_union = xe2::adaptive_k_u_enabled();
            const char* ak = std::getenv("XE_DFLASH_ADAPTIVE_K");
            li.adaptive_k = !(ak != nullptr && std::string(ak) == "0");
            li.max_concurrent = max_concurrent;
            li.moe_cache = moe_cache.enabled;
            li.gpus = 1;
            li.block_size = df_block;
            li.dflash_k = dflash_k;
            li.dflash_k_set = set_dflash_k;
            locality_k = xe2::plan_locality_k(li);
            if (locality_k.on()) {
                std::printf("[dflash2-q4] locality-K: C = 1 draft ceiling %d, lifts to %d while XE_ADAPTIVE_K_U "
                            "locality (rho < %.2f) and acceptance hold\n", locality_k.base, locality_k.full,
                            xe2::Qwen4LocalityKCeiling::kRhoOn);
            }
        }
        const int dflash_k_full = locality_k.on() ? locality_k.full : 0;
        if (!moe_cache.enabled && l0.total_vram_bytes_ >= (20ULL << 30)) {
            if (mtp_k > 0 && max_concurrent > 1) {
                req_decode_batch = std::max(req_decode_batch, std::min(xe2::kQ4ExactVerifyRows, max_concurrent * (mtp_k + 1)));
            }
            if (!dflash_dir.empty() && max_concurrent > 1 && max_concurrent <= xe2::kSwarmMaxSlots) {
                req_decode_batch = std::max(req_decode_batch, std::min(xe2::kMaxMultiSlotVerifyM, max_concurrent * (std::min(dflash_k, 7) + 1)));
            }
        }
        if (prefill_chunk == 0 && !moe_cache.enabled && max_seq >= 4096 && l0.total_vram_bytes_ >= (20ULL << 30)) {
            // Auto-upgrade to 4096-token prefill chunks when resident weights + KV + post-engine reserves
            // leave >= 3.5 GiB headroom (M=2048 -> M=4096 scratch delta is ~0.81 GiB).
            try {
                const auto census = xe2::qwen4_pp_census(model_dir);
                uint64_t est_bytes = census.front_extra + census.back_extra;
                for (uint64_t b : census.layer_bytes) est_bytes += b;
                // Unified KV with several slots shares one oversubscribed pool: count 4 GiB, or one full slot if larger.
                est_bytes += !kv_unified ? kv_all_slots
                           : (kv_pool_bytes > 0) ? kv_pool_bytes
                           : std::min(kv_all_slots, std::max<uint64_t>(kv_slot_bytes, 4ULL << 30));
                if (max_concurrent > 1) est_bytes += (uint64_t)(max_concurrent - 1) * (76ULL << 20);
                if (req_decode_batch > 8) est_bytes += 96ULL << 20;
                est_bytes += vision_reserve_bytes;
                if (!dflash_dir.empty()) est_bytes += 1536ULL << 20;
                if (l0.total_vram_bytes_ > est_bytes + xe2::vram_reserve_bytes() + (2560ULL << 20)) {
                    chunk = 4096;
                }
            } catch (...) {}
        }
        req_decode_batch = std::clamp(req_decode_batch, 8, std::min(32, chunk));
        xe2::Qwen4Engine engine(l0, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, 0, 1, nullptr, moe_cache, kv_layout,
                                0, -1, kv_unified, kv_pool_bytes, req_decode_batch);
        if (no_graph) engine.use_graph_replay_ = false;
        if (prefill_layer_slice > 0) {
            xe2::q4_check_prefill_layer_slice_supported(prefill_layer_slice, tp_size, pp_size, pp_auto, want_loop,
                                                        qwen4_full_type, engine.cfg_.num_layers);
            std::printf("[prefill-layer-slice] enabled: %d layers/slice across %d layers (lazy stash arena)\n",
                        prefill_layer_slice, engine.cfg_.num_layers);
        }
        if (!loop_dir.empty() && loop_depth > 1) engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        uint64_t drafter_vram_bytes = 0;
        if (!dflash_dir.empty()) {
            const uint64_t df_before = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
            dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(engine, kernel_dir, dflash_dir, model_dir,
                                                                dflash_vocab_map, nullptr, q4_enable_chain);
            const uint64_t df_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
            drafter_vram_bytes = (df_after >= df_before) ? (df_after - df_before) : 0ULL;
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        uint64_t vision_vram_bytes = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (!resolved_vis.empty()) {
                uint64_t vram_before = l0.alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(l0, kernel_dir, resolved_vis, model_dir,
                                                                    vision_residency, vision_image_cache_bytes);
                if (vision_enc->cfg_.out_hidden_size != engine.cfg_.hidden_size) {
                    throw std::runtime_error("Fail-closed: vision out_hidden_size (" + std::to_string(vision_enc->cfg_.out_hidden_size) +
                                             ") does not match decoder hidden_size (" + std::to_string(engine.cfg_.hidden_size) + ")");
                }
                const uint64_t vram_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                vision_vram_bytes = (vram_after >= vram_before) ? (vram_after - vram_before) : 0ULL;
                double wt_mib = (double)vision_vram_bytes / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                print_vision_enabled(*vision_enc, wt_mib, vision_reserve_bytes);
            }
        }
        auto emit_single_mem_summary = [&](uint64_t pc_bytes, uint64_t pc_nvme_bytes, uint64_t extra_df_bytes) {
            xe2::MemSummary ms;
            ms.devices.push_back(engine.vram_breakdown(device_idx, vision_vram_bytes, drafter_vram_bytes + extra_df_bytes));
            ms.ram.available_bytes = xe2::read_host_mem_available_bytes();
            ms.ram.ple_table_bytes = engine.ngram_table_.table_bytes();
            ms.ram.ple_mode = engine.ngram_table_.residency_mode_label();
            if (ms.ram.ple_mode == "nvme") {
                ms.ram.ple_nvme_cache_bytes = (uint64_t)engine.ngram_table_.cache_bytes();
            }
            ms.ram.moe_host_bytes = engine.moe_pinned_bytes_;
            ms.ram.vision_ram_bytes = vision_enc ? vision_enc->host_weight_bytes() : 0ULL;
            ms.ram.prefix_cache_bytes = pc_bytes;
            ms.ram.prefix_nvme_quota_bytes = pc_nvme_bytes;
            xe2::print_mem_summary_stderr(ms);
        };
        if (eval_seq_in.empty() && eval_prefill_in.empty()) {
            const int wm = dflash ? (q4_ext_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
            engine.warmup_graphs(wm, /*include_topk=*/serve_mode || (sp.temperature > 0.0f));
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
        if (!eval_prefill_in.empty()) return run_qwen4_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, engine.max_batch_);
        if (serve_mode) {
            auto hcfg = make_http_cfg();
            hcfg.max_concurrent = max_concurrent;
            hcfg.thinking_budget_enforced = true;
        hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            std::shared_ptr<xe2::NvmePrefixStore> nvme_store;
            if (nvme_prefix_cli.enabled && prefix_cache.enabled() && prefix_cache.max_bytes() > 0) {
                xe2::NvmePrefixConfig ncfg;
                ncfg.dir = nvme_prefix_cli.dir;
                ncfg.max_bytes = nvme_prefix_cli.max_bytes();
                ncfg.kv_layout = kv_layout;
                ncfg.model_identity_hash = xe2::compute_q4_model_identity_hash(
                    model_dir, engine.cfg_.num_layers, engine.cfg_.hidden_size,
                    engine.cfg_.num_kv_heads, engine.cfg_.head_dim, engine.cfg_.vocab_size,
                    /*tp_size=*/1, /*pp_size=*/1, engine.has_loop_adapter() ? engine.loop_depth() : 1,
                    "single");
                nvme_store = std::make_shared<xe2::NvmePrefixStore>(std::move(ncfg));
                prefix_cache.attach_tier3(nvme_store);
            }
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.prefix_cache_refusals = [&prefix_cache] { return prefix_cache.capture_refusal_stats(); };
            hcfg.vision = (vision_enc != nullptr);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = engine.has_loop_adapter() ? engine.loop_depth() : 1;
            if (engine.has_loop_adapter()) {
                hcfg.loop_sha256 = engine.loop_sha256();
                hcfg.loop_zero_gates = engine.loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : "none");
            // A prompt the unified KV pool cannot hold is refused as HTTP 400 before any header is sent.
            hcfg.kv_pool_capacity_tokens = [&engine] { return engine.kv_unified() ? engine.kv_pool_capacity_tokens() : 0; };
            hcfg.kv_pool_explain = [&engine](int tokens) {
                return xe2::kv_admit_message(engine.kv_pool_alone(tokens), tokens, engine.kv_pool_capacity_tokens(),
                                             engine.kv_pool_chunk_bytes());
            };
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_image_cache_stats = [vp] { return vp->image_cache_stats(); };
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            }
            std::string t3_note;
            if (nvme_store) {
                t3_note = " + nvme tier3=" + nvme_prefix_cli.dir + " (quota=" +
                          std::to_string(nvme_prefix_cli.max_gb) + " GiB, io=" +
                          xe2::nvme_io_mode_name(nvme_store->io_mode()) + ")";
            }
            std::printf("[prefix-cache] %s (live-slot reuse%s%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""),
                        t3_note.c_str());
            if (max_concurrent > 1) {
                std::vector<std::unique_ptr<xe2::Qwen4DFlash2Drafter>> extra_dflash;
                std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafter_ptrs{};
                uint64_t extra_df_bytes = 0;
                if (dflash) {
                    const uint64_t ex_before = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                    drafter_ptrs[0] = dflash.get();
                    const int n_df = std::min(max_concurrent, xe2::kSwarmMaxSlots);
                    for (int s = 1; s < n_df; ++s) {
                        extra_dflash.push_back(std::make_unique<xe2::Qwen4DFlash2Drafter>(
                            engine, kernel_dir, dflash_dir, model_dir, dflash_vocab_map, dflash.get()));
                        drafter_ptrs[(size_t)s] = extra_dflash.back().get();
                    }
                    const uint64_t ex_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                    extra_df_bytes = (ex_after >= ex_before) ? (ex_after - ex_before) : 0ULL;
                }
                Qwen4BatchScheduler<xe2::Qwen4Engine> sched(engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                          &prefix_cache, vision_enc.get(), decode_steps_per_prefill,
                                                          drafter_ptrs, std::min(dflash_k, 7), prefill_layer_slice);
                hcfg.vram_gib = (double)l0.alloc_device_bytes_ / 1073741824.0;
                hcfg.kv_pool_exhausted = [&sched] { return sched.kv_pool_exhausted(); };
                emit_single_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                        nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL, extra_df_bytes);
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                });
            }
            emit_single_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                    nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL, 0ULL);
            xe2::Q4LiveSlotState live_state;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                Qwen4PromptVision vision(vision_enc.get(), req.prompt_ids, req.images);
                run_qwen4_any(engine, dflash.get(), dflash_k, suffix_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              &vision, req.system_prefix_tokens, prefill_layer_slice, dflash_k_full);
                return st;
            });
        }
        emit_single_mem_summary(0ULL, 0ULL, 0ULL);
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        Qwen4PromptVision vision(vision_enc.get(), prompt, cli_images);
        int rc = run_qwen4_any(engine, dflash.get(), dflash_k, suffix_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, &vision, 0, prefill_layer_slice, dflash_k_full);
        finish_cli_io(dec);
        return rc;
    }

    if (qwen3_hybrid_type) {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen3Hybrid engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        std::string q3_mtp_path = (mtp_weights_cli && mtp_weights_cli[0] != '\0') ? mtp_weights_cli : "";
        xe2::Qwen3HybridEngine engine(l0, kernel_dir, model_dir, max_seq, prefill_chunk, q3_kv_quant, {}, 0, q3_mtp_path);
        if (!eval_seq_in.empty()) return run_qwen3_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, engine.max_batch_);
        if (!eval_prefill_in.empty()) return run_qwen3_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, engine.max_batch_);
        return run_qwen3(engine, make_http_cfg);
    }

    if (model_type == "nemotron_h") {
        xe2::NemotronHEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        // --prefill-chunk 1 runs the prompt one decode step per token; serial, serve and DFlash share the chunk size.
        const int chunk = xe2::nemotron_h_prefill_chunk(prefill_chunk, xe2::NemotronHEngine::kMaxChunk);
        if (serve_mode) {
            // One sequence: KV for max_seq and the Mamba state are allocated with the engine, so max_seq is the whole
            // admission limit (prepare_openai_request refuses a longer prompt with HTTP 400). Each request starts at
            // position 0, which clears the recurrent state; no prefix cache (prefix_cache stays false).
            auto hcfg = make_http_cfg();
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.thinking_budget_enforced = true;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens, 0, req.stop_on_eos, eos_ids,
                                  req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        if (!dflash_dir.empty()) {
            // Decided before the drafter loads: a bypassed run must not load it or enable the engine's taps.
            const char* bypass = xe2::nemotron_h_dflash_bypass(sp.reports_logprobs(), !dump_logits_path.empty(), io.structured,
                                                               io.thinking_budget != nullptr);
            if (bypass) {
                std::printf("[dflash-nh] bypassed: %s needs serial decode; the drafter is not loaded\n", bypass);
            } else {
                xe2::NemotronHDFlashDrafter drafter(engine, kernel_dir, dflash_dir);
                int rc = run_nemotron_h_dflash_session(engine, drafter, prompt, chunk, max_tokens, dflash_k, stop_on_eos, eos_ids,
                                                       sp, io);
                finish_cli_io(dec);
                return rc;
            }
        }
        int rc = run_llama_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "llama" || model_type == "qwen3") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Llama/Qwen dense engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
        const char* llama_i8_env = std::getenv("XE_LLAMA_KV_INT8");
        const bool llama_i8_env_off = llama_i8_env != nullptr && llama_i8_env[0] != '\0' && std::strcmp(llama_i8_env, "0") == 0;
        const bool llama_kv_int8 = (kv_quant == xe2::Q4KvQuant::Int8 || (!kv_quant_explicit && xe2::env_flag_on("XE_LLAMA_KV_INT8"))) && !llama_i8_env_off;
        if (kv_quant == xe2::Q4KvQuant::Int8 && !llama_kv_int8) {
            std::fprintf(stderr, "[llama] XE_LLAMA_KV_INT8=0: using BF16 KV despite --kv-quant int8\n");
        }
        xe2::LlamaDenseEngine engine(l0, kernel_dir, model_dir, max_seq, llama_kv_int8);
        if (no_graph) engine.use_graph_replay_ = false;
        if (serve_mode) {
            auto hcfg = make_http_cfg();
            hcfg.thinking_budget_enforced = true;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                  suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_llama_session(engine, prompt, chunk, max_tokens,
                                   suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type != "gemma4") {
        throw std::runtime_error(
            "Unsupported model_type '" + model_type + "' (fail-closed DNR-014). "
            "Supported families: qwen3_5 / qwen3_5_text (XeBit4/3.6m/3), inkling2_loop (NVFP4/MXFP8), gemma4 (XeBit4), llama (XeBit4). "
            "For arbitrary BF16/FP8/AWQ/GGUF models, use vLLM XPU or llama.cpp.");
    }
    xe2::KvDtype kv_dtype = xe2::KvDtype::BF16;
    if (kv_dtype_str == "bf16") kv_dtype = xe2::KvDtype::BF16;
    else if (kv_dtype_str == "bf16-shared") kv_dtype = xe2::KvDtype::BF16_SHARED;
    else if (kv_dtype_str == "int8-shared") kv_dtype = xe2::KvDtype::INT8_SHARED;
    else { std::fprintf(stderr, "Unsupported --kv-dtype: %s\n", kv_dtype_str.c_str()); return 1; }
    const bool g4_has_drafter = !dflash_dir.empty() || mtp_k > 0;
    xe2::Gemma4Engine engine(l0, kernel_dir, model_dir, max_seq, kv_dtype, moe_cache, prefill_chunk,
                             /*allow_t2_default=*/prefix_cache_enabled, /*has_drafter=*/g4_has_drafter);
    // The engine owns its prefill row limit (128, or the E4B chunk); never exceed it.
    int chunk = (prefill_chunk > 0) ? std::min(prefill_chunk, engine.max_batch_) : engine.max_batch_;
    if (no_graph) engine.use_graph_replay_ = false;
    if (!eval_seq_in.empty()) return run_gemma4_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
    if (!eval_prefill_in.empty()) return run_gemma4_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, chunk);
    std::unique_ptr<xe2::Gemma4DFlashDrafter> g4_dflash;
    if (!dflash_dir.empty()) g4_dflash = std::make_unique<xe2::Gemma4DFlashDrafter>(engine, kernel_dir, dflash_dir);
    std::unique_ptr<xe2::Gemma4MtpDrafter> g4_mtp;
    if (mtp_k > 0) g4_mtp = std::make_unique<xe2::Gemma4MtpDrafter>(engine, mtp_model_dir);
    if (engine.t2_cache_ && (g4_dflash || g4_mtp)) {
        throw std::runtime_error("Fail-closed: XE_GEMMA4_PREFIX_CACHE=1 (gemma4_t2_v1) does not snapshot drafter state; "
                                 "drop --dflash / --mtp-k or set XE_GEMMA4_PREFIX_CACHE=0");
    }
    // Logprobs, --dump-logits, a thinking budget and structured output under XE_NO_STRUCTURED_SPEC=1 use the serial path.
    auto run_gemma4_any = [&](const std::vector<int>& p, int max_tok, bool stop_eos, const xe2::SamplingParams& s,
                              const std::string& dump_path, const SessionIO& io, SimpleLivePrefixState* live = nullptr) {
        if (xe2::structured_spec_allowed(io.structured) && !s.reports_logprobs() && dump_path.empty() && !io.thinking_budget) {
            if (g4_dflash) return run_gemma4_spec_session(engine, *g4_dflash, p, chunk, max_tok, dflash_k, stop_eos, eos_ids, s, io, live);
            if (g4_mtp) return run_gemma4_spec_session(engine, *g4_mtp, p, chunk, max_tok, mtp_k, stop_eos, eos_ids, s, io, live);
        }
        return run_gemma4_session(engine, p, chunk, max_tok, suffix_k, stop_eos, eos_ids, s, dump_path, io, live);
    };
    if (serve_mode) {
        auto hcfg = make_http_cfg();
        hcfg.prefix_cache = prefix_cache_enabled;
        hcfg.drafter = g4_mtp ? "mtp" : (g4_dflash ? "dflash" : "none");
        hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
        SimpleLivePrefixState live_state;
        SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
        return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
            GenerateStats st;
            SessionIO io = make_server_io(req, std::move(cb), st);
            run_gemma4_any(req.prompt_ids, req.max_tokens, req.stop_on_eos, req.sampling, "", io, live_ptr);
            return st;
        });
    }
    Tokenizer::StreamDecoder* dec = nullptr;
    SessionIO io = make_cli_io(dec);
    int rc = run_gemma4_any(prompt, max_tokens, stop_on_eos, sp, dump_logits_path, io);
    finish_cli_io(dec);
    return rc;
}

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
