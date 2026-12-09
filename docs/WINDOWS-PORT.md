# Windows port

> Goal: `xe-serve` was Linux-only. This port brings it to Windows (MSVC / x64) while keeping Linux and Windows on
> **one source tree**; the platform is selected at compile time by `_WIN32`.
> Baseline: `v0.11.1` (`3ea4c7f`), kernel pack unchanged at `v0.11.0`.
> Result: the MSVC Release and the Linux/GCC build paths coexist, and end-to-end inference, HTTP and MTP were measured
> on Windows (section 6).
>
> **The build entry point selects the platform**: Linux keeps `./install.sh` and `cmake --build build -j`; Windows uses
> `build.ps1` at the repository root, which downloads the same SHA-256-verified kernel pack that `install.sh` pins
> instead of compiling kernels locally.

---

## 1. Scope

The original Linux dependencies fall into four groups, and the port is organised along them:

| Area | POSIX dependencies | Call sites |
|---|---|---|
| Networking / HTTP | `socket/bind/listen/accept/poll/send/recv/shutdown`, `netinet/*`, `arpa/inet.h`, `MSG_NOSIGNAL`, `POLLRDHUP` | `http_server.cpp`, `http_connection.hpp`, `http_worker_pool.hpp`, `http_sse.hpp`, `agent_launcher.hpp` |
| File I/O | `open/pread/fstat/mmap/munmap/madvise/posix_fadvise/O_DIRECT` | `safetensors.*`, `qwen4_ngram.hpp`, `qwen4_moe_tiers.hpp` |
| Memory / system info | `posix_memalign`, `mlock/munlock`, `getrlimit/setrlimit(RLIMIT_MEMLOCK)`, `/proc/meminfo` | `l0_runtime.cpp`, `qwen4_ngram.hpp`, `qwen4_moe_tiers.hpp`, `gemma4_model.cpp`, `qwen4_model.cpp`, `qwen4_prefix_cache.hpp` |
| Process / environment / paths | `fork/execv/execvp/waitpid/kill/setsid/dup2`, `readlink("/proc/self/exe")`, `setenv/unsetenv`, `popen/pclose`, `mkdir/chmod/rename` | `agent_launcher.hpp`, `addons.hpp`, `update_check.hpp`, `main.cpp` |

Change size: `src/platform.hpp` is new (both implementations), 19 files were touched, and the diff is `+386 / −444`
lines once the POSIX calls are gone. The engine only calls `xep::*`, so `src/` contains no second engine code path
and no `#ifdef` scattered through business logic.

---

## 2. Design

A single platform layer, `src/platform.hpp` (namespace `xep`), implements the primitives above and the rest of the
engine calls it. The same semantics (positional reads, non-blocking sends, invalid-handle tests, error codes) were
spread over a dozen files; keeping them in one place is what keeps the `errno` contract, the handle types and the
close paths from drifting apart file by file.

Inside the header the two platforms are split by a compile-time switch:

```cpp
#if !defined(_WIN32)
// POSIX: socket/poll/pread/mmap/mlock/fork/execvp/popen, XDG directories, sh syntax
#else
// Win32: Winsock2 / overlapped positional reads / CreateFileMapping / VirtualLock / CreateProcess, LOCALAPPDATA
#endif
```

Both halves export the same API, so `http_server.cpp`, `safetensors.cpp`, `qwen4_ngram.hpp` and the rest are one
file for both platforms. The Windows half defines `NOMINMAX` / `WIN32_LEAN_AND_MEAN` globally and includes
`winsock2.h` before `windows.h` to avoid the Winsock 1 conflict.

Linux semantics are unchanged: `mem_lock_range()` still raises `RLIMIT_MEMLOCK` before `mlock` + `MADV_HUGEPAGE`;
`madvise(MADV_RANDOM / MADV_SEQUENTIAL / MADV_DONTNEED)` still runs on the original paths; the runtime directory is
still `${XDG_RUNTIME_DIR:-/tmp}/xe-serve`; `env` / `--dry-run` still emit `export`/`unset` and `exec`; process
launch is still `fork` + `execvp`.

### 2.1 Types and invalid values

```cpp
using sock_t = intptr_t;   // holds a SOCKET (UINT_PTR)
using fd_t   = intptr_t;   // holds a HANDLE
constexpr sock_t kInvalidSock = -1;   // == INVALID_SOCKET
constexpr fd_t   kInvalidFd   = -1;   // == INVALID_HANDLE_VALUE == (HANDLE)-1
```

Both invalid values happen to be `-1`, so an existing `fd < 0` failure test converts safely to
`fd == xep::kInvalidFd` without a separate sentinel.

### 2.2 POSIX → Win32 mapping

| Primitive | Windows implementation | Notes |
|---|---|---|
| `socket/bind/listen/accept/connect` | same-named Winsock2 APIs | `WSAStartup(2.2)` runs once (`net_init()`, function-local static) |
| `poll()` | `WSAPoll` | Input is `xep::pollfd`; each entry is copied into a `WSAPOLLFD` and `revents` is copied back |
| `send()` + `MSG_NOSIGNAL` | `net_send` with flag 0 | Windows has no `SIGPIPE`, so nothing to mask; a closed peer surfaces as `WSAECONNRESET` → `ECONNRESET` |
| `send()` + `MSG_DONTWAIT` | `net_send_nb` | Winsock has no such flag: flip the socket with `ioctlsocket(FIONBIO)`, send, restore |
| `SO_RCVTIMEO/SO_SNDTIMEO` + `timeval` | `net_set_timeout(fd, opt, ms)` | Winsock takes a `DWORD` of milliseconds for these options |
| `socklen_t` | `int` | Length argument of `accept` |
| `POLLRDHUP` | defined as 0 | Peer disconnects are detected via `POLLHUP/POLLERR/POLLNVAL` and `recv == 0` |
| `open` + `O_RDONLY` | `file_open_read` → `CreateFileA` | `FILE_SHARE_READ\|WRITE` with `FILE_FLAG_OVERLAPPED` so positional reads are allowed |
| `open` + `O_DIRECT` | as above plus `FILE_FLAG_NO_BUFFERING` | Alignment is the caller's job (4 KiB buffer, aligned offset) |
| `pread` | `file_pread` → `ReadFile` + `OVERLAPPED.Offset` | Thread-safe; one completion event per thread (3.1) |
| `fstat` | `GetFileSizeEx` | |
| `mmap(PROT_READ, MAP_PRIVATE)` | `CreateFileMapping` + `MapViewOfFile` | The section handle is closed immediately; the view keeps it alive |
| `munmap` | `UnmapViewOfFile` | |
| `madvise` / `posix_fadvise(DONTNEED)` | no-op | Windows has no per-file page-cache eviction call |
| `mlock/munlock` | `VirtualLock/VirtualUnlock` | Bounded by the process working-set quota |
| `posix_memalign` | `_aligned_malloc` / `_aligned_free` | Must be paired; the result cannot go to `free` |
| `/proc/meminfo: MemAvailable` | `GlobalMemoryStatusEx().ullAvailPhys` | |
| `readlink("/proc/self/exe")` | `GetModuleFileNameA` | |
| `kill(pid, 0)` | `OpenProcess(SYNCHRONIZE)` + `WaitForSingleObject(0)` | |
| `kill(pid, SIGTERM)` | `OpenProcess(PROCESS_TERMINATE)` + `TerminateProcess` | No catchable signal can be delivered |
| `/proc/<pid>/comm`, `/cmdline` | `QueryFullProcessImageNameA` | Used to check that a pidfile points at xe-serve |
| `fork` + `execv` (detached) | `CreateProcess` + `DETACHED_PROCESS\|CREATE_NEW_PROCESS_GROUP` | stdin from `NUL`, stdout/stderr to the log file |
| `execvp` (foreground) | `CreateProcess` + `WaitForSingleObject` | Returns the child exit code |
| `setsid/dup2/close` | `STARTUPINFO` handle redirection above | No manual dup needed |
| `setenv/unsetenv` | `_putenv_s` | An empty string deletes the variable |
| `popen/pclose` | `_popen/_pclose` | The update check's `2>/dev/null` becomes `2>NUL` |
| `mkdir/chmod` | `std::filesystem::create_directories` | No permission-bit concept |
| `rename` | `MoveFileEx(MOVEFILE_REPLACE_EXISTING\|WRITE_THROUGH)` | Overwriting atomic replace |

### 2.3 Directory conventions

| Purpose | Linux | Windows |
|---|---|---|
| Runtime directory (pid/log) | `${XDG_RUNTIME_DIR:-/tmp}/xe-serve` | `%LOCALAPPDATA%\xe-serve` |
| Add-on install root | `$XDG_DATA_HOME/xe-serve/addons` or `~/.local/share/...` | `%LOCALAPPDATA%\xe-serve\addons` |
| Update-check cache | `$XDG_CACHE_HOME/xe-serve` or `~/.cache/xe-serve` | `%LOCALAPPDATA%\xe-serve\cache` |
| User home | `$HOME` | `%USERPROFILE%` (falls back to `HOMEDRIVE+HOMEPATH`) |

Explicit environment variables such as `XDG_*` and `XE_SERVE_ADDONS` still win, which keeps tests and custom
deployments working.

---

## 3. Key implementation decisions

### 3.1 Positional reads need `OVERLAPPED`, and the handle event cannot be shared

The MoE tier cache and the PLE table both read "one handle, many worker threads, independent offsets". The Windows
equivalent is `ReadFile` with `OVERLAPPED.Offset/OffsetHigh`, but **if `hEvent` is left null on concurrent positional
reads, the completion is signalled on the file handle instead**; threads then steal each other's completion and read
into the wrong buffer, a silent data corruption. The implementation therefore uses one manual-reset event per thread
(`thread_local`) and calls `ResetEvent` before each read:

```cpp
inline HANDLE pread_event() {
    thread_local HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    return ev;
}
```

That keeps concurrency correct without creating kernel objects on the hot NVMe read path. The path was verified with
4 threads × 300 random-offset reads.

### 3.2 EOF tail fallback for unbuffered reads

`FILE_FLAG_NO_BUFFERING` requires length and offset to be sector-aligned and **must not cross end-of-file**. When a
table's data section is not a multiple of 4 KiB, a read rounded up to 4 KiB fails. `Qwen4NgramTable` therefore keeps
a buffered handle (`fd_buf_`) under NVME residency and falls back to one buffered read whenever the unbuffered read
comes up short:

```cpp
long long got = xep::file_pread(fd_, io_buf, want, base);
if ((got < 0 || got < (long long)need) && fd_buf_ != xep::kInvalidFd) {
    const long long b = xep::file_pread(fd_buf_, io_buf, want, base);
    if (b > got) got = b;
}
```

The MoE `MoePreadPool` already had a buffered-fd fallback; only the type of `fd_dir/fd_buf` changed to `xep::fd_t`.

### 3.3 Non-blocking send without `MSG_DONTWAIT`

The SSE heartbeat thread must "return immediately if the frame cannot be sent", and the Winsock `send` has no such
flag. `net_send_nb` switches the socket to non-blocking with `ioctlsocket(FIONBIO)`, sends, and switches back. **This
requires that sends are serialized**: on the SSE path the heartbeat and the worker's data frames are both sent while
holding the same mutex inside `HttpSseHeartbeat`, so no concurrent send can overlap the switch. The window is tiny and
errors are translated, so a heartbeat that hits `EAGAIN` simply defers its next deadline by 250 ms, matching the
original behaviour.

### 3.4 No `fork`: `exec` becomes "child process + exit code"

`xe-serve agent <harness>` / `xe-serve addon install` used to `fork` and `execvp`, replacing the process image.
Windows cannot replace an image, so the child is started with `CreateProcess`, the parent waits, and the exit code is
returned as-is:

- Foreground (harness, `hf` CLI): `exec_wait(args, inherit_io=true)`; the harness exit code is the result.
- Background (managed serve): `spawn_detached`, stdin from `NUL`, stdout/stderr appended to
  `%LOCALAPPDATA%\xe-serve\agent-<port>.log`.
- The command line uses `cmd.exe`-style quoting (`win_quote`: double the backslashes, escape before a quote).
- `hf` / `huggingface-cli` / most harnesses are `.cmd` shims on Windows; when a direct `CreateProcess` fails, the call
  falls back to `cmd.exe /d /s /c "<cmdline>"`. `cmd.exe` is used on that fallback path only.
- When no executable can be started, `exec_wait` returns 127 and the caller tries the next candidate name
  (`hf` → `huggingface-cli`).

The port also fixed a defect it exposed: `agent` set `XE_SERVE_API_KEY` in the **parent** only. `CreateProcess`
inherits the parent environment so the child saw it, but the command line carried no `--api-key`, so any future change
to environment inheritance would silently drop authentication. `--api-key <key>` is now also appended to the child
arguments, so both paths hold.

### 3.5 `__uint128_t` → `_umul128`

The Lemire fastrange in `qwen4_ngram.hpp` (`(h * slots) >> 64`) used GCC's `__uint128_t`. MSVC takes the high 64
bits with `_umul128`, wrapped as `mul_hi_u64`, with the GCC branch kept:

```cpp
static uint64_t mul_hi_u64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0; _umul128(a, b, &hi); return hi;
#else
    return (uint64_t)(((__uint128_t)a * b) >> 64);
#endif
}
```

### 3.6 `mlock` semantics differ per platform

Both platforms share `xep::mem_lock_range(p, n, &limit_gib)`, but the implementations differ:

- **Linux (unchanged)**: raise `RLIMIT_MEMLOCK` as needed (the 8 MiB default cannot hold a 10–30 GiB PLE table), then
  `mlock` the whole table and apply `MADV_HUGEPAGE`. On failure it falls back to `MADV_RANDOM` plus demand paging, and
  the log still prints the rlimit in GiB with the `ulimit -l unlimited` hint.
- **Windows**: `VirtualLock` is bounded by the process working-set quota and a whole 10–30 GiB table usually fails, so
  locking is best-effort:

1. Try `VirtualLock` on the whole table; on success record `ram-pinned`.
2. On failure record `mmap-fast` (demand paging) and log a hint to raise the working-set limit.
3. With `XE_FORCE_RAM_PREFAULT=1`, still touch one byte per page across 8 threads.

The log lines and residency markers keep their original names so the two platforms stay comparable.

### 3.7 Headers and compiler dialects

- The `#pragma GCC diagnostic` block in `qwen4_vision.cpp` is wrapped in `#if defined(__GNUC__)` and skipped by MSVC;
  `stat` + `S_ISDIR` became `std::filesystem::status/is_directory`.
- The hand-written AVX-512 / AVX2 kernels in `qwen4_ngram.hpp` stay on the GCC branch (`__attribute__((target))`) and
  fall back to scalar decoding under MSVC; `__builtin_cpu_supports` in `select_decode_int8_fn` sits inside that same
  branch and does not affect compilation. This path only affects PLE row-decode throughput, not correctness.

---

## 4. Per-file changes

| File | Change |
|---|---|
| `src/platform.hpp` | **New.** POSIX half (original semantics) + Win32 half (2.2 table), same `xep::*` API, selected at compile time by `_WIN32`. |
| `CMakeLists.txt` | New MSVC branch: `/O2 /W3 /MP /EHsc /utf-8 /bigobj /Zc:__cplusplus /permissive-`, `NOMINMAX`/`WIN32_LEAN_AND_MEAN`/`_CRT_SECURE_NO_WARNINGS`; `find_path`/`find_library` locate the Level Zero SDK's `ze_api.h` and `ze_loader.lib`; links `ze_loader` + `ws2_32`. Sources are factored into `XE_SERVE_SOURCES`, the optional test target gets the same MSVC branch, and the non-MSVC branch keeps its original flags. |
| `src/safetensors.hpp` | `MappedFile::fd` and `H2DStream::Fds` become `xep::fd_t` with `xep::kInvalidFd` as the invalid value. |
| `src/safetensors.cpp` | Positional reads go through `file_pread`; `open(O_RDONLY\|O_DIRECT)` through `file_open_read(direct)`; `mmap/munmap` through `file_mmap_read`/`file_munmap`; `fstat` through `file_size`; `posix_fadvise` through `file_fadvise_dontneed`; `madvise` through `file_advise_sequential` / `file_evict_pages` (no-ops on Windows). |
| `src/qwen4_ngram.hpp` | `meminfo` → `xep::mem_available_bytes`; the whole `mmap/madvise/mlock/rlimit` block moves to `mem_lock_range` + `file_advise_*` (Linux still raises `RLIMIT_MEMLOCK` → `mlock` → `MADV_HUGEPAGE`; Windows uses best-effort `VirtualLock`, 3.6); `__uint128_t` → `mul_hi_u64`; the NVME handle keeps a buffered fallback (3.2); `read_span` drops its `EINTR` loop (Win32 reads have no such semantics). |
| `src/qwen4_moe_tiers.hpp` | `fd_dir_/fd_buf_/Job::fd` become `xep::fd_t`; `posix_memalign` → `aligned_alloc_ptr`, `free` → `aligned_free`; `posix_fadvise` → `file_fadvise_dontneed`; the probe and fallback logic in `choose_mode` is untouched, only the calls changed. |
| `src/l0_runtime.cpp` | Imported host memory (the target of `zexDriverImportExternalPointer`) moves from `posix_memalign` to `aligned_alloc_ptr`, and its three release sites to `aligned_free`. 4 KiB alignment and pre-touch are preserved. |
| `src/gemma4_model.cpp`, `src/qwen4_model.cpp`, `src/qwen4_prefix_cache.hpp` | The three duplicated `/proc/meminfo` parsers collapse into `xep::mem_available_bytes()`. |
| `src/qwen4_vision.cpp` | `stat`/`S_ISDIR` → `std::filesystem`; GCC pragmas guarded. |
| `src/http_server.cpp` | Send/receive/poll/listen all move to `xep::net_*`; `fd`/`cfd` become `xep::sock_t`; `inet_pton` → `net_pton_v4` (`inet_pton` on Linux, `InetPtonA` on Windows); `timeval` timeouts → `net_set_timeout`; `SIGPIPE` handling moves into `net_init` (POSIX only) and signals go through `std::signal`. |
| `src/http_connection.hpp` | Timeouts and `TCP_NODELAY` use `net_set_timeout` / `net_set_int_opt`; `fd` becomes `xep::sock_t`. |
| `src/http_worker_pool.hpp` | Queue and active-set containers become `xep::sock_t`; `close` → `net_close`, `shutdown` → `net_shutdown`; `pollfd` is `xep::pollfd`. |
| `src/http_sse.hpp` | Heartbeat sends use `net_send_nb` (3.3); `shutdown` uses `net_shutdown`. |
| `src/agent_launcher.hpp` | `http_get_local` is a cross-platform socket client (non-blocking connect, `SO_ERROR` check, timeout); pidfile checks use `process_alive` / `process_image_contains`; `stop` uses `process_terminate`; spawning uses `spawn_detached`; `resolve_self_exe` uses `self_exe_path`; foreground exec uses `exec_wait`; `rename` → `replace_file`; the runtime directory comes from `runtime_dir()` (`XDG_RUNTIME_DIR`/`/tmp` on Linux, `%LOCALAPPDATA%` on Windows); `env`/`--dry-run` use the native `shell_*` syntax; child arguments gain `--api-key` (3.4). |
| `src/addons.hpp` | The `hf` download uses `exec_wait` and drops `fork`/`waitpid`/`WIFEXITED`; the add-on root comes from `local_appdata()`; `fs::path` arguments to `printf` are explicitly `.string()`. |
| `src/update_check.hpp` | `popen/pclose` → `pipe_open`/`pipe_close`, discarded stderr via `kStderrToNull` (`2>/dev/null` on Linux, `2>NUL` on Windows); the cache directory comes from `cache_dir()`; `rename` → `replace_file`; `mkdir` → `make_dirs`. |
| `src/main.cpp` | `kernels/` discovery uses `xep::self_exe_path()` instead of `readlink`, and now accepts a candidate directory only when it contains `.bin`/`.spv` modules, so `build-win\kernels\` is selected over the source-only `kernels/`; 14 lines of `setenv/unsetenv` (17 calls) become `xep::set_env/unset_env`; `<unistd.h>` is gone. |
| `build.ps1` | **New.** Windows build entry point: locates VS 2022 and its bundled CMake, configures and builds `build-win\`, downloads the pinned kernel archive to `build-win\` and extracts it into `build-win\kernels\` by default, and stages a release tree plus zip with `-Package` (fetching an absent executable or archive first). Parses under Windows PowerShell 5.1 and pwsh 7 (no here-strings, ASCII-only). |
| `.gitignore` | Adds `build-win/`, `build-static/`, `dist/`. |
| `kernels/build_all.sh`, `kernels/*.cl` | **Unchanged.** Windows does not compile kernels, so the Linux kernel build and the 0-spill / kernel-count gate stay exactly as on `main`. |
| `tests/test_kernel_manifest.py`, `install.sh` | **Unchanged.** The module list and pack pin stay in `install.sh`, which `build.ps1` reads for the release tag, SHA-256 and module names. |
| `CHANGELOG.md` | Adds the Windows port entry under `[Unreleased]`. |

---

## 5. Building

Linux and Windows use different entry points over the same sources.

### 5.1 Linux (unchanged)

```bash
./install.sh --install-bin          # verify the kernel pack, build, install to ~/.local/bin/xe-serve
cmake --build build -j              # incremental C++ rebuild
./kernels/build_all.sh              # rebuild the AOT kernel packs (0-spill gate)
```

### 5.2 Windows

Requires VS 2022 (MSVC 19.44), CMake 3.20+ and the Intel Level Zero SDK (`1.33.1` here). `ze_loader.dll` is installed
into `C:\Windows\System32` by the Intel graphics driver, so nothing extra is deployed at runtime.

```powershell
.\build.ps1                        # configure build-win\, build Release + install the released kernel pack
.\build.ps1 -Package               # stage and zip a release tree, fetching only what is missing
.\build.ps1 -Config Debug -Clean   # fresh Debug build (keeps the kernel archive and build-win\kernels\)
```

The script finds VS through `vswhere` and uses its bundled CMake. The equivalent manual commands:

```powershell
& "<VS>\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" `
    -S . -B build-win -G "Visual Studio 17 2022" -A x64
& "<VS>\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" `
    --build build-win --config Release --parallel
```

Point at a non-default SDK location explicitly:

```powershell
.\build.ps1 -LevelZeroRoot "D:\path\to\LevelZeroSDK\1.33.1"
# or cmake ... -DLEVEL_ZERO_ROOT="D:\path\to\LevelZeroSDK\1.33.1"
```

Output: `build-win\Release\xe-serve.exe`.

The kernel pack is unpacked into `build-win\kernels\`, which the engine's `kernels/` lookup reaches as the parent of
the executable's own directory, so no flag is needed:

```powershell
.\build-win\Release\xe-serve.exe serve --model <model-dir>
```

Pass `--kernels <dir>` only to run against a different module directory.

### 5.3 Release package

`-Package` stages a runnable tree under `build-win\dist\xe-serve\` and zips it to
`build-win\dist\xe-serve-v<version>-win64.zip` (about 28 MiB compressed, 104 MiB unpacked):

```
xe-serve.exe               the engine
ze_loader.dll              Level Zero loader (from the Intel graphics driver)
msvcp140.dll               app-local MSVC runtime, from VC\Redist\MSVC\<newest>\x64\Microsoft.VC*.CRT
msvcp140_atomic_wait.dll
vcruntime140.dll
vcruntime140_1.dll
kernels\                   25 modules × 2 architectures + SPIR-V (75 files)
start.ps1                  launcher that forwards all arguments
LICENSE
```

The exe's import table needs those five DLLs, which is why the package is not just the executable; the engine also
loads `kernels\` by module name at startup and fails with
`no compatible AOT (.bin) or SPIR-V (.spv) kernel module found` when it is absent. Everything sits in one directory, so
extracting the archive is the whole installation — no setup, no admin rights. Model weights are not included, and the
archive carries no README: usage lives in this file and in the repository README.

The step fails closed instead of producing a broken archive: it requires a release configuration (a Debug build
imports the debug CRT), a complete kernel pack (all 25 modules present as `*_bmg_g21.bin` + `*_bmg_g31.bin` + `.spv`),
`ze_loader.dll` from `-LevelZeroRoot\bin` or `System32`, and all four runtime DLLs from the newest VC redist. A missing
executable or kernel pack is built/fetched first, so `-Package` never packages a stale tree; `-PackageDir <path>` moves
the output elsewhere.

`start.ps1` is assembled from an ASCII string array rather than a here-string, which keeps `build.ps1` free of
non-ASCII text and here-string terminators, so it parses identically under Windows PowerShell 5.1 and pwsh 7 whatever
line endings the checkout produced.

```powershell
.\build.ps1 -Package               # build whatever is absent, then package
.\build.ps1 -Clean -Package        # force both rebuilds, then package
```

### 5.4 Kernel packs

The kernel binaries are release artifacts, independent of the host OS, so Windows uses the official pack
(`xe-serve-kernels-v0.12.0.tar.gz`) unchanged — no ocloc, no Python and no oneAPI install is needed. `build.ps1` reads
`KERNEL_PACK_VERSION`, `KERNELS_SHA256` and `KERNEL_STEMS` from `install.sh` (one pin for both platforms) and keeps two
fixed paths under the build directory:

```
build-win\xe-serve-kernels-<tag>.tar.gz    the downloaded archive (the cache)
build-win\kernels\                         the 75 .bin/.spv modules, always extracted from it
```

The archive is the cache, so the rule is "download only when the archive is absent":

1. **archive present** → verify its SHA-256 against the pin (a mismatch deletes it and falls through to the download),
   then re-extract it; no network access,
2. **archive absent** → download
   `https://github.com/SergiioB/xe-serve/releases/download/<tag>/xe-serve-kernels-<tag>.tar.gz` with `curl.exe` (falling
   back to `Invoke-WebRequest` with TLS 1.2) to `<tarball>.part`, verify the SHA-256, then rename it into place,
3. **extract** with `tar.exe` into `build-win\kernels\`, replacing any earlier `.bin`/`.spv` set, and fail closed when the
   pack lacks a module this checkout needs.

The download therefore happens once per build tree: `build-win\kernels\` can be deleted at any time and is rebuilt from
the archive, and `-Clean` wipes the CMake tree while keeping both the archive and the extracted modules. Delete the
archive (or use a different `-BuildDir`) to force a fresh download. The pack lives in the build tree rather than in the
source tree, so a Windows checkout never gains 75 generated files.

Compiling kernels on Windows is out of scope: `kernels/build_all.sh` (Linux, unchanged from `main`) remains the only
kernel compiler and the only enforcer of the 0-spill / kernel-count gate. To rebuild locally, use a Linux host (or
WSL), make the new tarball, and drop it into `build-win\` (or extract it into `build-win\kernels\` directly).

---

## 6. Verification

### 6.1 Compilation

| Item | Result |
|---|---|
| Full MSVC Release build through `build.ps1` | **0 errors**, prints `xe-serve 0.11.1` |
| New warnings | **0** (`/W3`) |
| Remaining warnings | 3 × `C4267` (`size_t → uint32_t` in `qwen3_hybrid_model.cpp`), present before the port and outside this change |
| POSIX branch syntax check | `g++ -std=c++2a -Wall -Wextra -fsyntax-only` over every `platform.hpp` API plus `qwen4_ngram.hpp` / `update_check.hpp`: 0 warnings |
| Full Linux build | Not run here: the local WSL has g++ 9 / CMake 3.16, below the project requirement (C++20 `std::ranges`, CMake 3.20). Confirmed by CI / a Linux machine |

### 6.2 Runtime

```
> xe-serve.exe --version
xe-serve 0.11.1

> xe-serve.exe --list-devices
  [0] Intel(R) Arc(TM) B580 Graphics | pci=0xe20b | ip=20.1.0 | arch=bmg_g21 | VRAM=11.60 GiB
```

Device enumeration exercises the Level Zero link and `zeInit`, IP-version detection (`bmg_g21`) and the VRAM report
path.

### 6.3 Platform-layer self-test

A temporary test program lived in the ignored `build-win/` (`platform_smoke.cpp` + `build-win/smoke/CMakeLists.txt`)
and covered, with an 8 MiB synthetic file and a loopback socket:

| Check | Result |
|---|---|
| Unaligned reads on the default handle (random offset/length, single thread) | PASS |
| **4-thread concurrent** random-offset reads on the default handle, byte-compared | PASS |
| **4-thread concurrent** 4 KiB-aligned reads on the unbuffered handle, byte-compared | PASS |
| Short read at EOF returns the actual byte count (100 B) | PASS |
| `CreateFileMapping` + `MapViewOfFile` first and last byte | PASS |
| `_aligned_malloc/free` 4 KiB-aligned allocation | PASS |
| `GlobalMemoryStatusEx` available memory | PASS |
| `GetModuleFileNameA` self path | PASS |
| Winsock listen/connect/poll/send/receive (`ping` → `pong`) | PASS |

Result: `platform smoke: PASS`.

### 6.4 Kernel pack on Windows

`build.ps1` downloads `xe-serve-kernels-v0.12.0.tar.gz` (SHA-256
`cc6b754fd0593f717d9f6a5c669c072f23c49a419c909cc741d17eabefbc12b4`, 24.7 MiB) to `build-win\` and verifies the
checksum before extracting it into `build-win\kernels\`. The result is 50 `.bin` files (25 modules × `bmg_g21` +
`bmg_g31`) plus 25 `.spv`, which is exactly the set `install.sh` accepts on Linux. Deleting `build-win\kernels\` and
rerunning prints `Reusing xe-serve-kernels-v0.12.0.tar.gz in ...` and re-extracts without touching the network; a
corrupted archive is detected by its hash and re-downloaded. `tests/test_kernel_manifest.py` passes on the shared
sources (25 modules / 250 gated kernel lookups).

### 6.5 End-to-end inference (`Qwen4-35B-A3B-XeBit4.3` + `ngram_lm4_row128.bin`, Arc B580)

Launch arguments (the B580 recipe from the README):

```
--model <ckpt> --ngram-table <ngram_lm4_row128.bin>
--moe-cache-slots auto --kv-quant int8 --max-seq 32768 --no-vision --no-mtp
```

| Check | Result |
|---|---|
| `inspect` | `qwen4_moe` / `XeBit4.3` / 18.19 GiB / **4.2931 bpw** |
| Weight load | 40 layers, `6.22 s`, `VRAM weights=2.22 GiB` |
| PLE table | `LM4_GLOBAL_ROW128`, 9.54 GiB, 160,003,584 rows, `residency=mmap-fast` (`VirtualLock` degraded as expected) |
| MoE cache | `K=143 of 256` slots per layer, `full pinned mirror (13.55 GiB), no tier-3 reads`, decode hit **75.1%** |
| Single generation | "The ocean is a vast body of salt water that covers most of the Earth's surface…", decode **44.06 tok/s** |
| **Greedy determinism** | Same prompt three times, `--print-tokens` sequences **identical** |
| Long prompt | 3,232-token prefill **2,127.3 tok/s**, correct answer (fox) |
| Prefix cache | Second request `cache=snapshot, matched=36`, prefill `233.7 ms → 10.8 ms` |
| Vision | `[vision] Loaded Qwen4 ViT (27L, D=1152, out=2048)` + 851.8 MiB of weights, inference **41.71 tok/s** |

`44 tok/s` matches the B580 plain range (`39–44 tok/s`) in the README.

### 6.6 HTTP layer

| Endpoint / behaviour | Result |
|---|---|
| `GET /health` | `{"status":"ok","model":"Qwen4-35B-A3B-XeBit4.3","device":"Intel(R) Arc(TM) B580 Graphics","vram_gib":10.10,...}` |
| `GET /v1/models`, `GET /v1/capabilities` | Complete structure, correct `protocols`/`endpoints`/`max_seq` |
| `GET /metrics` | Every `xe_serve_*` metric readable, counters advance with requests |
| `POST /v1/chat/completions` (non-streaming) | Works, **44.66 tok/s** |
| `POST /v1/chat/completions` (`stream:true`) | SSE per-token push, `data:` frames and `[DONE]` correct |
| `POST /v1/messages` (Anthropic) | Works, `thinking` block and `usage` complete |
| 4-way concurrency (`--max-concurrent 4`) | 4/4 succeed, `kv_pool_exhausted_total = 0` |
| Graceful shutdown (`--idle-exit 25s`) | Exit code **0**, log shows `Shutdown complete.` |

### 6.7 MTP speculative decoding (`--mtp-weights qwen4_mtp_1207_xebit4.safetensors`)

Three prompts × three configurations, all greedy. **Every configuration produced a token sequence identical to the
serial run** — the project's "bit-exact speculative parity" invariant (`ndiff = 0`) confirmed on Windows.

| Prompt | Configuration | Decode | vs serial | Accept rate | ndiff |
|---|---|---|---|---|---|
| Single-sentence prose (31 tok) | serial | 44.20 tok/s | — | — | — |
| | `--mtp-k 3` | **51.37** | **1.16×** | 61.3% | **0** |
| B-tree explanation (127 tok) | serial | 62.11 tok/s | — | — | — |
| | `--mtp-k 2` | **78.42** | **1.26×** | 59.6% | **0** |
| | `--mtp-k 3` | 74.07 | 1.19× | 45.0% | **0** |
| Python merge (159 tok) | serial | 60.35 tok/s | — | — | — |
| | `--mtp-k 2` | **83.48** | **1.38×** | **78.0%** | **0** |
| | `--mtp-k 3` | 81.33 | 1.35× | 63.6% | **0** |

- Model load: `[Qwen4-MTP] Loaded MTP weights override ... (65 tensors)`, `mtp=yes, draftV=32768`,
  `VRAM weights 2.22 → 2.69 GiB`.
- Per-depth statistics (`by_d`) match the Linux records: prose `d0=82% d1=75% d2=67%`, code `d0=90% d1=73%` — accept
  rate falls with draft depth in the same way.
- In-step timing breakdown is emitted normally: `draft ≈ 1.0–1.5 ms`, `verify ≈ 25–32 ms`, `commit ≈ 0.5 ms`.
- For the code prompt, `K=2` beats `K=3` (78.0% vs 63.6% accept rate), the opposite of the documented `--mtp-k 3`
  recommendation for code on this 12 GB card; that is a VRAM/bandwidth trade-off, not a porting difference.
- The HTTP path behaves the same: `/v1/capabilities` reports `drafter = mtp`, `/metrics`
  `xe_serve_spec_drafted_tokens_total` / `_accepted_tokens_total` accumulate, and SSE streaming coexists with
  speculation (`85.76 tok/s`, 62 `data:` frames + `[DONE]`).

**Host-memory constraint (not a porting defect)**: on 48 GB of RAM, one `--moe-cache-slots auto` instance holds a
13.55 GiB pinned mirror plus a 9.54 GiB PLE mapping. Starting a second instance makes the first `zeMemAllocHost` fail
with `Level Zero error 0x70000002` (`ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY`) — correct fail-closed behaviour, identical
to the Linux memory semantics, just the capacity limit of a 48 GB machine.

---

## 7. Known differences and limitations

1. **No buffered-page eviction**: `posix_fadvise(DONTNEED)` is a no-op on Windows, so `XE_EVICT_WEIGHTS` and the MoE
   `drop_cache` no longer actually release file cache. A hard RAM cap relies on `FILE_FLAG_NO_BUFFERING` (NVME
   residency, MoE direct/bounce modes) instead of eviction hints.
2. **`O_DIRECT` semantics differ**: Windows requires lengths and offsets to be **sector**-aligned and forbids crossing
   EOF; Linux's `O_DIRECT` alignment rules are looser. The buffered fallback (3.2) covers this, but drives with
   sectors larger than 4 KiB (for example native 8K-sector drives) still need measurement.
3. **`mlock` is only best-effort**: `VirtualLock` on a large table usually fails and degrades to demand paging, so PLE
   cold-read performance can be below Linux `ram-pinned`.
4. **No `fork`**: `agent` foreground execution becomes "child process + wait" (the Linux side also uses `exec_wait`,
   which is equivalent for callers), so forwarding `Ctrl+C` depends on the console signalling the whole process group.
5. **`env` / `--dry-run` emit native syntax**: on Windows `xe-serve env <harness>` prints `$env:K = 'V'` and
   `Remove-Item Env:K -ErrorAction SilentlyContinue` for unset variables, and the `--dry-run` command prefix is `&`;
   on Linux it remains `export`/`unset` and `exec`.
6. **`POLLRDHUP` is weaker**: Windows has no half-close event, so a peer's `shutdown(SHUT_WR)` only shows up once `FIN`
   arrives, through `recv == 0` or `POLLHUP`; worst-case idle detection on long-lived connections can lag Linux
   slightly.
7. **ANSI paths**: `CreateFileA`/`ifstream`/`GetModuleFileNameA` are used throughout, so path encoding follows the
   system ANSI code page. Model directories containing characters outside it (some emoji, rare CJK) may fail to open.
   Moving to a UTF-8 manifest or the wide-character APIs is the follow-up.
8. **Kernel packs are downloaded, never compiled on Windows**: `build.ps1` fetches the SHA-256-verified release archive
   into `build-win\` and extracts it into `build-win\kernels\` (6.4), so Windows always runs the exact binaries Linux
   ships. Editing `kernels/*.cl` therefore has no effect until a new pack is built on Linux with
   `kernels/build_all.sh` and dropped into `build-win\`, or a release is cut.
9. **No difference observed**: the Qwen4 weight format, KV quant, prefix cache, KV pool, MoE three-tier cache, vision
   pipeline and TP/PP logic are untouched.

---

## 8. Not yet verified

Measured locally: end-to-end inference, the full HTTP protocol surface, streaming SSE, 4-way concurrency, prefix cache,
long prompts, vision, the `--moe-cache-slots auto` three-tier cache (`full pinned mirror`, no tier-3 reads) and **MTP
speculative decoding (K=2/3, up to 159 tokens, `ndiff = 0`)**. Remaining:

| Item | Reason | Suggestion |
|---|---|---|
| DFlash / DFlash-2 speculation (`ndiff = 0`) | No DFlash drafter locally (MTP already covers the speculative path) | `xe-serve addon install dflash` or place one manually, then run `--dflash-k 7` |
| NVMe PLE (`--ngram-residency nvme`) | `auto` resolves to `ram/mmap-fast` at 48 GB RAM | Force `--ngram-residency nvme` and check `o_direct=yes` plus cache hit rate |
| MoE tier-3 NVMe reads | The default `--moe-host-gb` auto covers all routed bytes | Force `--moe-host-gb 4` to reach tier-3 and see which mode the probe picks (`direct`/`bounce`/`buffered`) |
| `agent` / `addon` child-process paths | The local execution environment forbids the program under test from spawning children | Run `xe-serve agent --list` and `xe-serve addon list` from a normal PowerShell |
| Multi-GPU TP / PP | Single-GPU machine | P2P capability and the `zexDriverImportExternalPointer` path need separate confirmation on Windows |
| Kernel pack vs. official binaries | No outbound network to GitHub Releases | Once reachable, download `xe-serve-kernels-v0.11.0.tar.gz` and compare the 0-spill result |
