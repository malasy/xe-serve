// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Optional model add-ons: pinned third-party artifacts xe-serve can install (through the `hf` CLI) and find.
// Serving never touches the network. A missing add-on is an error that names the install command.
#include "json_mini.hpp"
#include "qwen4_loop_adapter.hpp" // sha256_file_hex, load_qwen4_loop_bundle_host
#include "platform.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2::addons {
namespace fs = std::filesystem;

struct PinnedFile {
    const char* path;   // repo-relative
    const char* sha256; // nullptr: small metadata file, checked by its loader instead
};

struct AddonSpec {
    const char* name;     // CLI name
    const char* dir_name; // folder on disk (HF repo basename)
    const char* repo;
    const char* revision; // 40-hex commit; install never follows a moving branch
    const char* license;  // as declared upstream
    const char* marker;   // file that identifies a usable copy, relative to a resolved folder
    std::vector<PinnedFile> files;
};

inline const std::vector<AddonSpec>& registry() {
    static const std::vector<AddonSpec> r = {
        {"loop", "Looped-Qwen4-35B-A3B", "sliderforthewin/Looped-Qwen4-35B-A3B",
         "7b08957d6bf36562a825e3c248285c37f6c361b6", "MIT", "loop_adapter_mlx.json",
         {{"mlx/default_t3/loop_adapter_mlx.safetensors", "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a"},
          {"mlx/default_t3/loop_adapter_mlx.json", nullptr},
          {"mlx/default_t2/loop_adapter_mlx.safetensors", "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee"},
          {"mlx/default_t2/loop_adapter_mlx.json", nullptr},
          {"README.md", nullptr}}},
        {"dflash", "Qwen4-35B-A3B-Dflash2", "RadixArk/Qwen4-35B-A3B-Dflash2",
         "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8", "Apache-2.0", "config.json",
         {{"model.safetensors", "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"},
          {"config.json", "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"},
          {"LICENSE", nullptr},
          {"README.md", nullptr}}},
    };
    return r;
}

inline const AddonSpec& spec(const char* name) {
    for (const auto& a : registry()) {
        if (std::string(name) == a.name) return a;
    }
    throw std::runtime_error(std::string("unknown add-on '") + name + "' (known: loop, dflash)");
}

// Adapter payloads that a bare --loop accepts: the two bundles `addon install loop` fetches, plus
// sushi/default_t3 (== the repo's loop/ folder), which loads bit-identical to mlx/default_t3
// (tests/test_loop_loader.cpp PASS 1). An explicit --loop <dir> accepts any bundle the loader verifies.
inline bool known_loop_sha(const std::string& sha) {
    static const char* known[] = {
        "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a", // mlx/default_t3
        "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee", // mlx/default_t2
        "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc", // sushi/default_t3 == loop/
    };
    for (const char* k : known) {
        if (sha == k) return true;
    }
    return false;
}

inline fs::path addons_root() {
    if (const char* e = std::getenv("XE_SERVE_ADDONS"); e && *e) return fs::path(e);
    if (const char* x = std::getenv("XDG_DATA_HOME"); x && *x) return fs::path(x) / "xe-serve" / "addons";
    return fs::path(xep::local_appdata()) / "xe-serve" / "addons";
}

// Where a bare flag looks, in order: the install folder, then a folder beside the checkpoint
// (~/models/<tier>/ next to ~/models/<add-on>/, the layout of `hf download --local-dir` and b70-launcher).
inline std::vector<fs::path> search_roots(const AddonSpec& a, const std::string& model_dir) {
    std::vector<fs::path> roots{addons_root() / a.dir_name};
    if (!model_dir.empty()) {
        fs::path m = fs::absolute(model_dir).lexically_normal();
        if (m.filename().empty()) m = m.parent_path(); // "~/models/X/" -> "~/models/X"
        roots.push_back(m.parent_path() / a.dir_name);
    }
    return roots;
}

// The loop bundle folder for `depth` inside `root`: root itself when it is a bundle, else the repo layout.
inline std::string loop_leaf_in(const fs::path& root, int depth) {
    if (fs::is_regular_file(root / "loop_adapter_mlx.json")) return root.string();
    const std::string d = std::to_string(depth);
    for (const std::string& sub : {"mlx/default_t" + d, "sushi/default_t" + d}) {
        if (fs::is_regular_file(root / sub / "loop_adapter_mlx.json")) return (root / sub).string();
    }
    if (depth == 3 && fs::is_regular_file(root / "loop" / "loop_adapter_mlx.json")) return (root / "loop").string();
    return "";
}

struct BundleMeta {
    int num_passes = -1;
    std::string sha256;
};

inline BundleMeta bundle_meta(const std::string& leaf) {
    std::ifstream f(leaf + "/loop_adapter_mlx.json");
    if (!f) throw std::runtime_error("LoopAdapter: cannot read " + leaf + "/loop_adapter_mlx.json");
    std::stringstream ss;
    ss << f.rdbuf();
    JsonVal m = JsonParser::parse(ss.str());
    BundleMeta out;
    if (m.has("num_passes") && m.at("num_passes").type == JsonVal::Number) out.num_passes = (int)m.at("num_passes").as_int(-1);
    if (m.has("sha256") && m.at("sha256").type == JsonVal::String) out.sha256 = m.at("sha256").as_str();
    return out;
}

struct LoopChoice {
    std::string dir;    // bundle folder passed to load_qwen4_loop_bundle_host
    int depth = 3;
    std::string sha256; // from the bundle JSON; the loader re-verifies it against the file
};

// arg: "" for a bare --loop, else a bundle folder or a repo root. depth: 0 = not given.
// Depth rule: an explicit --loop-depth wins; else a bundle folder sets its own depth; else 3
// (the adapter author's published default). A mismatch reaches the loader, which fails closed.
inline LoopChoice resolve_loop(const std::string& arg, int depth, const std::string& model_dir) {
    const int want = depth > 0 ? depth : 3;
    auto finish = [&](const std::string& leaf) {
        BundleMeta bm = bundle_meta(leaf);
        return LoopChoice{leaf, depth > 0 ? depth : (bm.num_passes > 0 ? bm.num_passes : want), bm.sha256};
    };
    if (!arg.empty()) {
        if (!fs::is_directory(arg)) throw std::runtime_error("--loop " + arg + ": no such folder");
        const std::string leaf = loop_leaf_in(arg, want);
        if (leaf.empty()) {
            throw std::runtime_error("--loop " + arg + ": no loop_adapter_mlx.json there or in its mlx/default_t" +
                                     std::to_string(want) + " folder");
        }
        return finish(leaf);
    }
    const AddonSpec& a = spec("loop");
    for (const fs::path& root : search_roots(a, model_dir)) {
        const std::string leaf = loop_leaf_in(root, want);
        if (leaf.empty()) continue;
        LoopChoice c = finish(leaf);
        if (!known_loop_sha(c.sha256)) {
            throw std::runtime_error("--loop found " + leaf + " (sha256 " + c.sha256.substr(0, 12) +
                                     "), which this build does not know. Pass --loop " + leaf +
                                     " to use it anyway, or run: xe-serve addon install loop");
        }
        return c;
    }
    throw std::runtime_error("--loop: the Looped-Qwen4-35B-A3B add-on is not installed (looked in " +
                             (addons_root() / a.dir_name).string() + " and beside --model). "
                             "Run: xe-serve addon install loop   (or pass --loop <folder>)");
}

// Bare --dflash: the drafter folder, or a clear error. The drafter loader checks its format.
inline std::string resolve_dir(const std::string& name, const std::string& model_dir) {
    const AddonSpec& a = spec(name.c_str());
    for (const fs::path& root : search_roots(a, model_dir)) {
        if (fs::is_regular_file(root / a.marker)) return root.string();
    }
    throw std::runtime_error(std::string("--") + name + ": the " + a.dir_name + " add-on is not installed. Run: xe-serve addon install " + name +
                             "   (or pass --" + name + " <folder>)");
}

// Extra VRAM of --loop on one rank (mirrors Qwen4Engine::attach_loop_adapter allocations).
// Qwen4-35B-A3B: 4 QSA (2 KV heads x 256) + 12 GDN (Hk 16, Hv 32) layers per extra pass.
inline uint64_t loop_kv_bytes_per_token(int depth, int tp = 1) {
    if (depth <= 1) return 0;
    const uint64_t hkv_local = (uint64_t)std::max(1, 2 / std::max(1, tp));
    const uint64_t per_qsa = 2ULL * hkv_local * 256ULL * 2ULL + 64ULL; // K + V + indexer pool
    return (uint64_t)(depth - 1) * 4ULL * per_qsa;
}

inline uint64_t loop_fixed_bytes(int depth, int max_batch, int tp = 1) {
    if (depth <= 1) return 0;
    const uint64_t t = (uint64_t)std::max(1, tp);
    const uint64_t hv = 32 / t, hk = 16 / t, c_qkv = (2 * hk + hv) * 128ULL, max_decode_batch = 8;
    const uint64_t gdn = hv * 128 * 128 * 4 + 16 * c_qkv * 2 + max_decode_batch * c_qkv * 2 + max_decode_batch * 2 * hv * 2;
    const uint64_t qsa_fixed = 64ULL * 128 * 2;                                   // idx_raw_k_ring
    const uint64_t per_pass = 12 * gdn + 4 * qsa_fixed;
    const uint64_t scratch_row = 8192ULL * 2 * 2 + 16384ULL * 4 + 128 * 4 + 8192ULL * 4 + 2 * 4 * 4;
    const uint64_t weights = depth == 3 ? 24515568ULL : 23891136ULL;              // mlx bundle file sizes
    return weights + (uint64_t)(depth - 1) * per_pass + (uint64_t)std::clamp(max_batch, 8, 2048) * scratch_row;
}

// ---------------------------------------------------------------------------------------------
// xe-serve addon list | path <name> [--depth 2|3] | install <name> | remove <name>   [--model <dir>]
// ---------------------------------------------------------------------------------------------
inline int run_hf_download(const AddonSpec& a, const fs::path& dest) {
    for (const char* prog : {"hf", "huggingface-cli"}) {
        std::vector<std::string> args = {prog, "download", a.repo};
        for (const auto& f : a.files) args.push_back(f.path);
        args.insert(args.end(), {"--revision", a.revision, "--local-dir", dest.string()});
        std::fflush(stdout); // keep [addon] lines ahead of the child's output
        const int rc = xep::exec_wait(args, /*inherit_io=*/true);
        if (rc == 127) continue; // not on PATH: try the next program name
        return rc;
    }
    std::fprintf(stderr, "addon install needs the Hugging Face CLI: pip install -U \"huggingface_hub[cli]\"\n");
    return 2;
}

inline int install(const AddonSpec& a) {
    const fs::path dest = addons_root() / a.dir_name;
    fs::create_directories(dest);
    std::printf("[addon] %s: %s@%.7s (license: %s) -> %s\n", a.name, a.repo, a.revision, a.license, dest.string().c_str());
    if (int rc = run_hf_download(a, dest); rc != 0) return rc;
    for (const auto& f : a.files) {
        const fs::path p = dest / f.path;
        if (!fs::is_regular_file(p)) {
            std::fprintf(stderr, "[addon] missing after download: %s\n", p.string().c_str());
            return 1;
        }
        if (f.sha256 && sha256_file_hex(p.string()) != f.sha256) {
            std::fprintf(stderr, "[addon] SHA-256 mismatch on %s (expected %s); file removed\n", p.string().c_str(), f.sha256);
            fs::remove(p);
            return 1;
        }
    }
    if (std::string(a.name) == "loop") { // full loader contract: JSON fields, tensor shapes, SHA vs JSON
        (void)load_qwen4_loop_bundle_host((dest / "mlx/default_t2").string(), 2);
        (void)load_qwen4_loop_bundle_host((dest / "mlx/default_t3").string(), 3);
    }
    std::printf("[addon] %s installed and verified\n", a.name);
    return 0;
}

inline std::string located(const AddonSpec& a, const std::string& model_dir, int depth) {
    try {
        if (std::string(a.name) == "loop") return resolve_loop("", depth, model_dir).dir;
        return resolve_dir(a.name, model_dir);
    } catch (const std::exception&) {
        return "";
    }
}

inline int run_addon_subcommand(int argc, char** argv) {
    std::string verb = argc >= 3 ? argv[2] : "list";
    std::string name, model_dir;
    int depth = 0;
    for (int i = 3; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (s == "--depth" && i + 1 < argc) depth = std::atoi(argv[++i]);
        else if (name.empty() && s.rfind("-", 0) != 0) name = s;
        else { std::fprintf(stderr, "addon: unexpected argument %s\n", s.c_str()); return 2; }
    }
    if (verb == "list") {
        for (const auto& a : registry()) {
            const std::string where = located(a, model_dir, depth);
            std::printf("%-7s %s@%.7s  license: %s\n        %s\n", a.name, a.repo, a.revision, a.license,
                        where.empty() ? ("not installed: xe-serve addon install " + std::string(a.name)).c_str() : where.c_str());
        }
        return 0;
    }
    if (name.empty()) { std::fprintf(stderr, "usage: xe-serve addon list | path|install|remove <loop|dflash>\n"); return 2; }
    const AddonSpec& a = spec(name.c_str());
    if (verb == "install") return install(a);
    if (verb == "path") {
        const std::string where = located(a, model_dir, depth);
        if (where.empty()) return 1;
        std::printf("%s\n", where.c_str());
        return 0;
    }
    if (verb == "remove") { // only the install folder; never a copy the user put beside a checkpoint
        const fs::path dest = addons_root() / a.dir_name;
        std::error_code ec;
        const auto n = fs::remove_all(dest, ec);
        std::printf("[addon] %s: removed %ju entries from %s\n", a.name, (uintmax_t)n, dest.string().c_str());
        return ec ? 1 : 0;
    }
    std::fprintf(stderr, "addon: unknown verb %s\n", verb.c_str());
    return 2;
}

} // namespace xe2::addons
