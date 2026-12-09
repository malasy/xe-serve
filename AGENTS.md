# AGENTS.md — `xe-serve`

Standalone C++20 Level-Zero inference engine with custom 0-spill Xe2 (Battlemage) OpenCL kernels for Intel Arc Pro B50 / B60 / B70 GPUs. Native C++20 binary: no Python runtime or PyTorch required; an optional official Docker image is published at `ghcr.io/sergiiob/xe-serve` (since `v0.7.1`).

> **Upgrading to `v0.14.0`?** Start with [`docs/AGENT-UPGRADE-v0.14.0.md`](docs/AGENT-UPGRADE-v0.14.0.md) (new 26-module/78-file kernel pack, 1M single-card `k8v4` KV + native XMX prefill, Tier-3 NVMe `XEP3 v1` prefix cache, zero-stall `--prefill-layer-slice`, `C=16` DFlash-2 swarm, `C=16/32` exact multi-slot XMX `515.2 / 536.1 tok/s` real sampling, DSpine `B=16` & `m16` single-pass projections, M3 XMX decode default ON, opt-in BF16 GDN `S_state`, INT8 TP=2 prefill collectives, Gemma-4 T2 COW default ON, Inkling-2 `decode128`, Llama INT8 KV, load-time `spillMemSize` gate, and `tools/xe_release_bench.py`, plus all `v0.13.1` NemotronH engine + CLI DFlash, strict thinking budgets, and GPU top-p sampling). Older hops: [`docs/AGENT-UPGRADE-v0.13.1.md`](docs/AGENT-UPGRADE-v0.13.1.md), [`docs/AGENT-UPGRADE-v0.13.0.md`](docs/AGENT-UPGRADE-v0.13.0.md), [`docs/AGENT-UPGRADE-v0.12.0.md`](docs/AGENT-UPGRADE-v0.12.0.md), [`docs/AGENT-UPGRADE-v0.11.1.md`](docs/AGENT-UPGRADE-v0.11.1.md), [`docs/AGENT-UPGRADE-v0.11.0.md`](docs/AGENT-UPGRADE-v0.11.0.md), [`docs/AGENT-UPGRADE-v0.10.0.md`](docs/AGENT-UPGRADE-v0.10.0.md), [`docs/AGENT-UPGRADE-v0.9.0.md`](docs/AGENT-UPGRADE-v0.9.0.md), [`docs/AGENT-UPGRADE-v0.8.1.md`](docs/AGENT-UPGRADE-v0.8.1.md), [`docs/AGENT-UPGRADE-v0.8.0.md`](docs/AGENT-UPGRADE-v0.8.0.md), [`docs/AGENT-UPGRADE-v0.7.1.md`](docs/AGENT-UPGRADE-v0.7.1.md), [`docs/AGENT-UPGRADE-v0.7.0.md`](docs/AGENT-UPGRADE-v0.7.0.md), [`docs/AGENT-UPGRADE-v0.6.0.md`](docs/AGENT-UPGRADE-v0.6.0.md), [`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md).

## Repo map

- `src/` — Engine, Level-Zero runtime (`l0_runtime.*`), model engines (`qwen4_model.*`, `qwen3_hybrid_model.*`, `gemma4_model.*`, `inkling2_model.*`, `llama_model.*`), HTTP protocols (`http_server.*`, `anthropic_api.hpp`, `responses_api.hpp`, `proto_common.hpp`), prefix cache (`qwen4_prefix_cache.hpp`), loop adapter (`qwen4_loop_adapter.hpp`), harness launcher (`agent_launcher.hpp`), platform layer (`platform.hpp` — POSIX + Win32, selected by `_WIN32`).
- `kernels/` — OpenCL C sources + AOT packs (`*_bmg_g21.bin`, `*_bmg_g31.bin`, `*.spv`) built via `kernels/build_all.sh` on Linux; the Windows port does not compile them and installs the same SHA-256-verified release pack that `install.sh` pins into `build-win\kernels\`.
- `tools/` — `xe_release_bench.py` (cross-release real-sampling before/after benchmark & Markdown comparison report), `xe_census.py` (unified safetensors/GGUF effective-bpw census & fit table), `convert_ngram_lm4.py`, `quantize_gemma4_12b_xebit4.py` (dense `gemma-4-12B-it` BF16 -> `XeBit4` with `--gptq`).
- `docs/` — `AGENT-UPGRADE-v0.5.0.md` to `AGENT-UPGRADE-v0.14.0.md` (per-version upgrade guides & checklists), `HARDWARE-SETUP-GUIDE.md`, `QUANTIZATION-TIERS.md` (4-tier ladder & GPU picker), `BENCHMARKS.md`, `DRAFTING-ARCHITECTURE.md`, `CASCADIA.md` (when to use open-source Cascadia, shared vs separate files, planned Cascadia-side adapter; OSS `labscommunity/cascadia` only).
- `tests/` — `audit_static.py` (12 static gates), `cpu_suites.py` (the GPU-free suite list CI runs; add every new `test_*.cpp` / `test_*.py` there, CI-wiring gate fails otherwise), `release_smoke_matrix.py`, unit tests (`test_*.cpp`), `test_tool_calling.py`.
- `CHANGELOG.md` — Keep-a-Changelog release history. Update on every user-visible change.

## Setup & build (Linux native)

Requires `intel-level-zero-gpu`, `libze1`, `libze-dev`, `cmake`, `g++` (C++20).

```bash
./install.sh --install-bin          # verify SHA-256 kernel pack, build & install ~/.local/bin/xe-serve
cmake --build build -j              # incremental C++ rebuild
./kernels/build_all.sh              # rebuild all AOT kernel packs + enforce 0-spill gate (needs ocloc)
```

## Setup & build (Windows / MSVC)

Same source tree; the platform is chosen at compile time (`_WIN32`). Requires VS 2022 with the C++ workload,
CMake 3.20+, Intel Level Zero SDK (`-LevelZeroRoot` / `%LEVEL_ZERO_ROOT%` when not under
`C:\Program Files\LevelZeroSDK`). See [`docs/WINDOWS-PORT.md`](docs/WINDOWS-PORT.md) for platform semantics.

```powershell
.\build.ps1                         # configure build-win\, compile Release + download/extract the released AOT kernel pack into build-win\kernels\
.\build.ps1 -Package                # stage build-win\dist\xe-serve-v<ver>-win64.zip (rebuilds only what is missing)
.\build-win\Release\xe-serve.exe serve --model <dir>
```

Never make the Windows path the only one: `install.sh`, `cmake --build build` and `kernels/build_all.sh` must keep
working unchanged.

## Quick Card Picker (Out-of-the-Box Recommendations — `v0.14.0`)

Use this table whenever recommending a model, context length, or launch command for an Intel Arc Battlemage rig (peak GDDR6 bandwidths: **B70/B65 `608 GB/s` · B60 & B580 `456 GB/s` · B570 `380 GB/s` · Pro B50 `224 GB/s`**; full measurement shapes, caveats, and receipts in [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) and [`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)):

| If You Own... | Best Default Model | Context Window | Observed / Expected Speed *(Measured On)* | Ready-to-Run Flags (`xe-serve serve ...`) |
|---|---|---|---|---|
| **1× Arc B570** (`10 GB`, `380 GB/s`) | `Gemma-4 12B Dense (XeBit4)` + DFlash *(100% resident, `8.82 GiB` @ `32K`, `v0.8.0` B70 fit)* or `Qwen4-35B-A3B-XeBit4.3` | `32K` fit-verified (`v0.6.0`, B70 `--vram-cap 9.2 GiB`, not native); `64K–128K` Qwen4 is fit-derived and unverified | `~60–75 tok/s` derived (32 GB RAM) / `~45–60` (16 GB RAM) *(B70 `--vram-cap 9.2 GiB` fit, `v0.6.0`; needs native B570 test)* | `--moe-cache-slots auto --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --kv-quant int8 --max-seq 32768 --no-vision --no-mtp` |
| **1× Arc B580** (`12 GB`, `456 GB/s`) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` + DFlash `K=4` | **`32K`** BF16 KV · **`128K`** w/ `--kv-quant int8\|int4` | **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** Qwen4 `1207` MTP **`98–123 tok/s`** (`0–32K`, `ndiff=0`, beats DFlash-2); Gemma-4 12B **`40.8 → 73.2 tok/s`** DFlash `K=4` (`96.1` batched) · **Capped-B70 sim (`v0.14.0`, `11.2 GiB`):** fast-MoE fix `98.7 → 101.4` serial (`+2.7%`, `ndiff=0`) | `--moe-cache-slots auto --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` *(use `--mtp-k 3` for code; `--no-mtp` for max cache slots)* |
| **1× Arc Pro B50** (`16 GB`, `224 GB/s`, 70W LP) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` | **`64K`** measured BF16 KV (`128K` configured but not filled in `PR #58`) | **Native (`v0.6.0`, `#40`, `@VisorDTE`):** `39–44 tok/s` plain (`1.5K–64K`), `4,017 tok/s` eff. prefill · **Native PR branch (post-`v0.9.0`, `PR #58`, `@arryndoestech`):** **`77.9 tok/s`** `1207` MTP `K=2` + Vision (`51.4` plain, `ndiff=0`) | `--moe-cache-slots auto --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 131072` |
| **1× Arc Pro B60** (`24 GB`, `456 GB/s`) | `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` *(100% resident)* | **`224K` / `112–128K` are `v0.5.0` `--vram-cap` fit checks, not native max-context receipts** | **Native (`v0.9.0`, `#59`, `@jds1-ai`):** **`98.9 tok/s`** plain · **`147.7–152.1 tok/s`** median `1207` MTP `K=3` (**`198.5`** code) · **`170 tok/s`** DFlash-2 (`v0.4.2`, `#3`) | `--max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --max-seq 131072` *(or `--dflash --dflash-k 7 --max-concurrent 2`)* |
| **1× Arc Pro B65 / B70** (`32 GB`, `608 GB/s`) | `Qwen4-35B-A3B-XeBit4.9` *(default)*, `XeBit6.1` Ultra, or `Qwen3.8-Flash-Next 180B` (`256K`, `64 GB RAM`) | **`1,048,576` (`1M`)** fit on `1× B70` (`v0.14.0`, `--kv-quant k8v4`, measured live to `505K`); `256K` live on `180B` Flash-Next | **Native B70 (`v0.14.0`, real sampling `T=1.0, P=0.95, K=20`):** **`1M`** `k8v4` fit · **`132.1 tok/s`** serial · **`174.9`** MTP-K2 · **`183.5`** DFlash-2 · **`515.2`** `C=16` / **`536.1 tok/s`** `C=32` plain multi-slot XMX · **`329.7 tok/s`** `C=16` DFlash-2 swarm · **`9.25×` lower `p99 TBT`** (`118.5 → 12.8 ms`, `slice=2`) · **`180B` Flash-Next:** `3.0K–3.7K` prefill & `33–39 tok/s` dec to `250K` (`100%` needle) · **Native B65 (`v0.9.0/v0.13.0`, `#55`/`#92`, `@timnevits`):** `118.6` serial · `169.5` `C=1` / `193.9` `C=2` / `218.5` `C=4` MTP | **Latency (`C=1..4`):** `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` · **Throughput (`C=16..32`):** `XE_GDN_SSTATE=bf16` plain `--max-concurrent 16` · **1M fit:** `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` |
| **2× Arc Pro B50 / B60 / B70** (`--tp 2`) | `XeBit4.9` (`2× B50`) · `XeBit6.1` Ultra (`2× B60/B70`) · `XeBit8.6` Max | **`256K` (`2× B50`), `768K` (`2× B60`), and `1M + Vision` (`2× B70`) are `v0.5.0` fit calculations, not full-context speed receipts** | **Native `2× B70` (`v0.14.0`):** **`13,145–13,899 tok/s`** P2P (`+9.4%`) / **`13,066`** Host-USM (`+14.3%`) INT8 prefill collectives (cross-exact) · **`2× B70` (`v0.8.1`):** `143` serial · **`256.0`** `1207` MTP `K=3` · `222–315` DFlash-2 · **Native `2× B60` (`v0.4.2`, `#3`):** `126–142` / `211–220 tok/s` | `--tp 2 --tp-collective-dtype int8 --max-concurrent 4 --mtp-k 3 --max-seq 1048576` *(or `--tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7`)* |
| **16 GB Host RAM PC** (any 10–16 GB Arc) | `Qwen4-35B-A3B-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE | `32K` measured in the capped-B70 fit (`64K–128K` is fit-derived) | Zero-bounce 3-tier `VRAM → RAM → O_DIRECT NVMe` (`ndiff = 0`; `66.6–93.1 tok/s` measured on B70 `--vram-cap`, `v0.6.0`; Tier-3 NVMe prefix spillover `3.11×` `61K` return at `0` extra RAM on `1× B70`, `v0.14.0`) | Add `--moe-host-gb 4 --ngram-table .../ngram_lm4_row128.bin --prefix-cache-mb 1024 --prefix-cache-nvme-dir <nvme_dir>` |

> **`v0.14.0` re-measured the `1× B70`, `2× B70`, and `11.2 GiB` capped-B70 figures above.** Every other card figure keeps the version and receipt it was measured on. `v0.14.0` builds on `v0.13.1` (NemotronH Lightning 30B-A3B engine + CLI DFlash, strict thinking budgets, GPU top-p sampling) and adds `1M` single-card `--kv-quant k8v4`, opt-in Tier-3 NVMe `XEP3 v1` prefix spillover, zero-stall `--prefill-layer-slice N`, `C=16` DFlash-2 swarm, exact pointer-table XMX multi-slot decode (`C=8/16/32`), default-ON M3 XMX decode attention, opt-in `XE_GDN_SSTATE=bf16`, and default-ON Gemma-4 Tier-2 COW prefix cache. Measure your own before/after delta with `python3 tools/xe_release_bench.py`.
> **NemotronH Lightning 30B-A3B (`xebit4_mixed`, `v0.13.1+`, `1x B70` only):** one GPU, one sequence (`serve` serializes requests; no prefix cache, no tools, no batching). `117.0 tok/s` model-card sampling (`T=1.0, P=0.95`), CLI `--dflash --dflash-k 7` (`21.7 GiB` peak VRAM): `183.0 tok/s` chat sampled (`54.9%` acceptance; use only above `~25%` acceptance). No B50/B60/B580 run yet.
> **Display tip (Issue #29):** Keep desktop monitors on the iGPU when possible — running a desktop compositor on the inference Arc card can cut decode throughput nearly in half.
> **`1207` MTP on 12–16 GB Arc cards (`v0.8.1`):** Uses only `11` MoE cache slots (`~0.5 GiB`, zero extra drafter repo) vs `24` slots (`~1.2 GiB`) for DFlash-2; in a `VRAM-cap sim on B70 (11.2 GiB)` (`B580` capacity), `1207` MTP `K=2/3` beats both plain and DFlash-2 on code and prose (`ndiff = 0`). Existing XeBit downloads can add `--mtp-weights .../qwen4_mtp_1207_xebit4.safetensors`.
> **Dual 124K+ chats (`v0.8.1` / `v0.14.0`):** Prefer `--kv-quant int8` (fits both `124K` chats in the default `4096 MiB` cache: `4/4` follow-up hits in `5.1 s`, `23.7 GiB` VRAM). On tight host RAM, add `--prefix-cache-nvme-dir <dir>` to spill cold snapshots to `O_DIRECT` NVMe (`3.11×` faster `61K` return at zero extra RAM).
> **Gemma-4 12B Dense (`v0.8.0` / `v0.14.0`):** `7.96 + 0.86 = 8.82 GiB` VRAM @ `32K` (`--kv-dtype bf16-shared`), `53.9 → 77.3 tok/s` on `1× B70` (`ndiff = 0` including `> 2048` wrap); standalone serving without a drafter now enables Tier-2 COW prefix cache by default (`4.96×` faster `4.8K` restore, `exact = True`). Native B580 receipt exists in Issue `#49`, while native B570/B50 speeds are not yet measured.

## Quantization tiers & context defaults

One unified metric computed by `python3 tools/xe_census.py <dir|gguf> --int8-runtime-head`:
`effective_bpw = 8 * decoder_weight_bytes / decoder_params` (host/NVMe PLE engram and MTP/shadow heads reported separately).

4 shipped `Qwen4-35B-A3B` tiers (`docs/QUANTIZATION-TIERS.md`), zero overlap:
- **Compact (`XeBit4.3`, `4.29 bpw`, `16.24 GiB` VRAM)** — `1× B570/B580/B50` (`--moe-cache-slots auto`) or `1× B60` (`224K` resident).
- **Standard (`XeBit4.9`, `4.91 bpw`, `18.74 GiB` VRAM)** — daily driver for `1× B65/B70` (`384K`) / `1× B60` (`112–128K`) / `2× B50` (`256K`).
- **Ultra (`XeBit6.1`, `6.11 bpw`, `23.66 GiB` VRAM)** — max `1× B70` quality (`192–224K`) / `2× B60` (`768K`) / `2× B70` (`1M + Vision`).
- **Max (`XeBit8.6`, `8.56 bpw`, `32.22 GiB` VRAM)** — all-W8A16 INT8 near-lossless (`2× B60` `256K`, `2× B70` `896K`).

**Context rule:** Never default recipes or auto-sizers to `128K` or low contexts when GPU VRAM fits more. Default to the largest practical context window up to `max_position_embeddings` (`1,048,576` on Qwen4).

## Invariants & verification

- **0-spill kernel gate:** Every dispatched OpenCL kernel must compile with 0 spills on both `bmg_g21` and `bmg_g31`.
- **Fail closed:** Never infer tensor quant format from filenames or shapes; reject unknown formats, mismatched loop depths, or unsupported penalties cleanly.
- **DMA safety:** Never return or free a host vector before `l0_.sync()` after `l0_.h2d()`.
- **Public hygiene:** No private host paths, LAN IPs, credentials, or tool/agent attribution in commits, code, or docs.
- **Bit-exact speculative parity:** Greedy `--mtp-k > 0` and `--dflash` must match serial greedy (`ndiff = 0`). Opt-in `XE_G4DF_BATCH_VERIFY=1` (Gemma-4 dense) and `XE_MOE_CPU_COLD=1|fast` (hybrid CPU+GPU cold MoE) are outside this guarantee.
- **Benchmark & claim hygiene (ZERO greedy speed inflation):**
  - **NEVER** publish `--greedy` (`temp=0`) `tok/s` as a headline speed figure in `README.md`, release notes, charts, social cards, or posts. Use `--greedy` **strictly** for `ndiff = 0` bit-exactness verification. Every published decode, speculative, or concurrent `tok/s` claim MUST use **real model-card sampling** (e.g. `T=1.0, P=0.95, K=20` on Qwen4) via `tools/xe_release_bench.py`.
  - **Full-context scaling curves required:** Prefill and decode benchmarks MUST be measured and plotted **across the whole context window** (e.g. `4K → 16K → 32K → 64K → 128K → 256K / 512K+`) so real context-depth falloff is always visible — NEVER cherry-pick a single `0K` or `8K` point.
  - **Honest hardware provenance:** NEVER present `--vram-cap` simulations on B70 as native B570/B580/B50/B60 receipts; always label them explicitly `VRAM-cap sim on B70`.
  - **Visual asset gate:** Follow `skills/xe-serve-release-visuals/SKILL.md` (Swiss-editorial HTML/CSS + SVG at 2× DPI + `ffmpeg` animated explainers) and visually inspect every generated `.png`/video frame before committing or posting to confirm zero overlap, zero clipping, zero greedy speed numbers, and accurate labels.

Run before every commit or release:

```bash
python3 tests/audit_static.py       # static, ABI, warning, DMA, Docker parity & hygiene gates
python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>] [--tp2]
```

## Contributor Skills Pack

Repository-local contributor skills live under `skills/` and install with the repository (or through the public skills installer). Load the narrowest skill for the PR, then add `xe-serve-contracts` whenever correctness, privacy, ABI, or release evidence is in scope:

| PR / question type | Skill to load |
|---|---|
| Engineering rules, fail-closed behavior, kernel ABI, DMA lifetime, privacy, release evidence | `skills/xe-serve-contracts/SKILL.md` |
| Whole-repository orientation, engine map, architectural invariants, measured dead ends | `skills/xe-serve-architecture/SKILL.md` |
| OpenCL/XMX kernel optimization, 0-spill proof, measured kernel PR | `skills/xe-serve-kernel-pr/SKILL.md` |
| DFlash-2, `1207` MTP, DSpark, suffix drafting, adaptive K, speculative verify parity | `skills/xe-serve-speculative-decoding/SKILL.md` |
| Unified paged KV, VRAM reserve, Tier-1/Tier-2 prefix cache, snapshots, QSA depth boundaries, `--kv-quant` | `skills/xe-serve-kv-and-prefix-cache/SKILL.md` |
| XeBit/INT8 formats, Hadamard rotation, census accounting, MoE VRAM/RAM/NVMe residency, LM4 PLE | `skills/xe-serve-quantization-and-moe-offload/SKILL.md` |
| OpenAI/Anthropic/Responses APIs, SSE, reasoning splitters, tools, structured outputs, metrics | `skills/xe-serve-serving-and-protocols/SKILL.md` |
| `--tp`, `--pp`, P2P/host relay, command-list graphs, graph keys/invalidation, multi-slot batching | `skills/xe-serve-multi-gpu-and-graphs/SKILL.md` |
| Adding a model architecture, checkpoint variant, tokenizer family, or conversion path | `skills/xe-serve-adding-a-model/SKILL.md` |
| Release charts, social cards, animated explainers, consumer-first release copy, visual truth gates | `skills/xe-serve-release-visuals/SKILL.md` |
| Upstream Intel XPU/Xe2 optimization and kernel-doctor reference material | `skills/intel-xpu-inference-optimisation/SKILL.md` |

The vendored upstream skill is hash-locked by `skills/intel-xpu-inference-optimisation/.upstream-sync.json`. Before release, verify the payload and public-hygiene scan with:

```bash
./tools/sync_xpu_skill.sh --check
```

Use `./tools/sync_xpu_skill.sh --from <local_checkout>` or `./tools/sync_xpu_skill.sh --ref <branch_or_tag>` to refresh it from upstream.

## Community

- **Discord:** https://discord.gg/VvJ5urCfva (discussion, support, native B570/B580/B50/B60/B65 benchmarks, and contributor coordination for `xe-serve`).
