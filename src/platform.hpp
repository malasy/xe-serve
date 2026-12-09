#pragma once
// ---------------------------------------------------------------------------------------------
// Platform layer: one API, two implementations.
//
// xe-serve was written against POSIX. This header supplies the same primitives on Win32/MSVC so
// that a single source tree builds on both platforms:
//   * sockets + poll with a POSIX-errno contract (Winsock2 wrappers on Windows)
//   * positional, thread-safe file reads (pread), read-only file mappings (mmap), page-cache hints
//   * 4 KiB-aligned heap allocation, memory locking, available-RAM probing
//   * process spawn/exec/wait/terminate and environment mutation
//   * self executable path, file replacement, cache/runtime directories, shell quoting
//
// The engine calls only these helpers. The platform is selected at build time: MSVC defines
// _WIN32 and CMake takes the Windows branch; every other toolchain keeps the POSIX code path.
// ---------------------------------------------------------------------------------------------

#if !defined(_WIN32)
// =============================================================================================
// POSIX (Linux and friends)
// =============================================================================================
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace xep {

using sock_t = int;
using fd_t = int;

constexpr sock_t kInvalidSock = -1;
constexpr fd_t kInvalidFd = -1;

// BSD-derived systems lack MSG_NOSIGNAL and use SO_NOSIGPIPE instead; a 0 flag is correct there
// because net_init() already ignores SIGPIPE for the whole process.
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

constexpr char kPathSep = '/';
// Name of this executable as it appears on disk.
constexpr const char* kExeName = "xe-serve";
// Trailing redirection that discards a command's stderr in the platform shell.
constexpr const char* kStderrToNull = " 2>/dev/null";
// Prefix the shell needs to hand the current process over to the harness command.
constexpr const char* kExecPrefix = "exec";
// Advice printed when a table could not be pinned in RAM.
constexpr const char* kMlockHint = "set `ulimit -l unlimited` for mlock=yes";

// -------------------------------------------------------------------------------------------
// Sockets
// -------------------------------------------------------------------------------------------
using pollfd = ::pollfd;

// Ignores SIGPIPE once per process: a client that drops mid-response must surface as EPIPE on the
// write instead of killing the server.
inline bool net_init() {
    static const bool ok = [] {
        std::signal(SIGPIPE, SIG_IGN);
        return true;
    }();
    return ok;
}

inline sock_t net_socket(int af, int type, int proto) {
    const int fd = ::socket(af, type, proto);
    return fd < 0 ? kInvalidSock : fd;
}

inline int net_bind(sock_t fd, const sockaddr* addr, int len) { return ::bind(fd, addr, (socklen_t)len); }
inline int net_listen(sock_t fd, int backlog) { return ::listen(fd, backlog); }

inline sock_t net_accept(sock_t fd, sockaddr* addr, int* len) {
    socklen_t sl = (socklen_t)(len ? *len : 0);
    const int s = ::accept(fd, addr, len ? &sl : nullptr);
    if (len) *len = (int)sl;
    return s;
}

inline int net_connect(sock_t fd, const sockaddr* addr, int len) { return ::connect(fd, addr, (socklen_t)len); }

inline long long net_send(sock_t fd, const void* buf, size_t n, int flags) {
    return (long long)::send(fd, buf, n, flags | MSG_NOSIGNAL);
}

inline long long net_recv(sock_t fd, void* buf, size_t n, int flags) { return (long long)::recv(fd, buf, n, flags); }

inline long long net_send_nb(sock_t fd, const void* buf, size_t n, int flags) {
    return (long long)::send(fd, buf, n, flags | MSG_NOSIGNAL | MSG_DONTWAIT);
}

inline int net_set_nonblocking(sock_t fd, bool on) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    flags = on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return ::fcntl(fd, F_SETFL, flags);
}

inline int net_set_timeout(sock_t fd, int opt, int ms) {
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    return ::setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
}

inline int net_set_int_opt(sock_t fd, int level, int opt, int val) {
    return ::setsockopt(fd, level, opt, &val, sizeof(val));
}

inline int net_get_int_opt(sock_t fd, int level, int opt, int* out) {
    socklen_t len = sizeof(*out);
    return ::getsockopt(fd, level, opt, out, &len);
}

inline int net_shutdown(sock_t fd, int how) { return ::shutdown(fd, how); }
inline int net_close(sock_t fd) { return ::close(fd); }

inline int net_poll(pollfd* fds, int nfds, int timeout_ms) { return ::poll(fds, (nfds_t)nfds, timeout_ms); }

inline int net_pton_v4(const char* text, in_addr* out) { return ::inet_pton(AF_INET, text, out); }

// -------------------------------------------------------------------------------------------
// Files: positional reads, read-only mappings, page-cache hints
// -------------------------------------------------------------------------------------------
inline fd_t file_open_read(const char* path, bool direct = false) {
    int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#else
    (void)direct;
#endif
    return ::open(path, flags);
}

inline void file_close(fd_t fd) {
    if (fd != kInvalidFd) ::close(fd);
}

// Thread-safe positional read. Returns bytes read (short at EOF) or -1 with errno set.
inline long long file_pread(fd_t fd, void* buf, size_t n, uint64_t off) {
    for (;;) {
        const ssize_t r = ::pread(fd, buf, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        return (long long)r;
    }
}

inline bool file_size(fd_t fd, uint64_t& out) {
    struct stat st{};
    if (fd == kInvalidFd || ::fstat(fd, &st) != 0) return false;
    out = (uint64_t)st.st_size;
    return true;
}

inline void* file_mmap_read(fd_t fd, size_t size) {
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    return p == MAP_FAILED ? nullptr : p;
}

inline void file_munmap(void* p, size_t size) {
    if (p != nullptr) ::munmap(p, size);
}

inline void file_fadvise_dontneed(fd_t fd, uint64_t off, size_t n) {
    if (fd != kInvalidFd) ::posix_fadvise(fd, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
}

// Mapping hints. Windows has no equivalents and falls back to the page-cache policy of the OS.
inline void file_advise_sequential(void* p, size_t size) {
    if (p != nullptr) ::madvise(p, size, MADV_SEQUENTIAL);
}
inline void file_advise_random(void* p, size_t size) {
    if (p != nullptr) ::madvise(p, size, MADV_RANDOM);
}
inline void file_advise_willneed(void* p, size_t size) {
    if (p != nullptr) ::madvise(p, size, MADV_WILLNEED);
}
inline void file_advise_hugepage(void* p, size_t size) {
    if (p != nullptr) ::madvise(p, size, MADV_HUGEPAGE);
}
inline void file_evict_pages(void* p, size_t size) {
    if (p != nullptr) ::madvise(p, size, MADV_DONTNEED);
}

// -------------------------------------------------------------------------------------------
// Memory
// -------------------------------------------------------------------------------------------
inline int mem_lock(void* p, size_t n) { return ::mlock(p, n); }
inline int mem_unlock(void* p, size_t n) { return ::munlock(p, n); }

// Pins the whole range. Raises RLIMIT_MEMLOCK first (the 8 MiB default cannot hold a PLE table) and
// enables transparent huge pages once the mapping is pinned. `limit_gib_out` receives the resulting
// limit in GiB, or -1 for unlimited. Returns false when the range stays unpinned.
inline bool mem_lock_range(void* p, size_t n, double* limit_gib_out = nullptr) {
    struct rlimit rl{};
    const bool have_rl = (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
    if (have_rl && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < n &&
        (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > rl.rlim_cur)) {
        struct rlimit up{rl.rlim_max, rl.rlim_max};
        if (::setrlimit(RLIMIT_MEMLOCK, &up) == 0) rl.rlim_cur = rl.rlim_max;
    }
    if (limit_gib_out) {
        *limit_gib_out = (have_rl && rl.rlim_cur != RLIM_INFINITY) ? (double)rl.rlim_cur / 1073741824.0 : -1.0;
    }
    if (::mlock(p, n) != 0) return false;
    // Only safe once pinned: MADV_HUGEPAGE on a demand-paged VMA amplifies 2 MiB faults per step.
    ::madvise(p, n, MADV_HUGEPAGE);
    return true;
}

// 4 KiB-aligned allocation that must be released with aligned_free.
inline int aligned_alloc_ptr(void** out, size_t align, size_t size) {
    void* p = nullptr;
    const int rc = ::posix_memalign(&p, align, size == 0 ? 1 : size);
    *out = (rc == 0) ? p : nullptr;
    return rc == 0 ? 0 : ENOMEM;
}
inline void aligned_free(void* p) { std::free(p); }

// MemAvailable from /proc/meminfo; 0 when the file is unreadable.
inline size_t mem_available_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    size_t avail = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            avail = (size_t)std::strtoull(line + 13, nullptr, 10) * 1024ULL;
            break;
        }
    }
    std::fclose(f);
    return avail;
}

// -------------------------------------------------------------------------------------------
// Processes
// -------------------------------------------------------------------------------------------
inline std::string self_exe_path() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    return std::string(buf);
}

inline int self_pid() { return (int)::getpid(); }

inline bool process_alive(pid_t pid) {
    if (pid <= 0) return false;
    return ::kill(pid, 0) == 0;
}

inline bool process_terminate(pid_t pid) {
    if (pid <= 0) return false;
    return ::kill(pid, SIGTERM) == 0;
}

// True when the running image of `pid` contains `needle` (guards pidfile reuse by another program).
inline bool process_image_contains(pid_t pid, const char* needle) {
    if (pid <= 0) return false;
    std::FILE* comm = std::fopen(("/proc/" + std::to_string(pid) + "/comm").c_str(), "r");
    if (comm != nullptr) {
        char name[256] = {0};
        const bool got = std::fgets(name, sizeof(name), comm) != nullptr;
        std::fclose(comm);
        if (got && std::strstr(name, needle) != nullptr) return true;
    }
    std::FILE* cmd = std::fopen(("/proc/" + std::to_string(pid) + "/cmdline").c_str(), "rb");
    if (cmd == nullptr) return false;
    std::string line;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), cmd)) > 0) line.append(buf, n);
    std::fclose(cmd);
    return line.find(needle) != std::string::npos;
}

// Runs a program and waits for it. Returns its exit code, or 127 when it cannot be started.
inline int exec_wait(const std::vector<std::string>& args, bool /*inherit_io*/ = true) {
    if (args.empty()) return 2;
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = ::fork();
    if (pid < 0) return 127;
    if (pid == 0) {
        ::execvp(argv[0], argv.data());
        ::_exit(127); // not on PATH: the caller tries the next program name
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

// Starts a program detached with stdin from /dev/null and stdout/stderr appended to `log_path`.
// Returns the child pid, or -1 on failure.
inline pid_t spawn_detached(const std::vector<std::string>& args, const std::string& log_path) {
    if (args.empty()) return -1;
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = ::fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        ::setsid();
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > 2) ::close(devnull);
        }
        const int logfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (logfd >= 0) {
            ::dup2(logfd, STDOUT_FILENO);
            ::dup2(logfd, STDERR_FILENO);
            if (logfd > 2) ::close(logfd);
        }
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    return pid;
}

// Captures a shell command's stdout. Pair with pipe_close.
inline std::FILE* pipe_open(const char* cmd) { return ::popen(cmd, "r"); }
inline int pipe_close(std::FILE* fp) { return ::pclose(fp); }

// -------------------------------------------------------------------------------------------
// Environment & paths
// -------------------------------------------------------------------------------------------
inline void set_env(const char* name, const char* value) { ::setenv(name, value, 1); }
inline void unset_env(const char* name) { ::unsetenv(name); }

inline std::string get_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

inline std::string home_dir() { return get_env("HOME"); }

// Data directory for user-installed content: $XDG_DATA_HOME or ~/.local/share.
inline std::string local_appdata() {
    std::string xdg = get_env("XDG_DATA_HOME");
    if (!xdg.empty()) return xdg;
    const std::string home = home_dir();
    if (home.empty()) return ".";
    return home + "/.local/share";
}

// Directory for the "is a newer release out" stamp. Empty when neither XDG_CACHE_HOME nor HOME is set.
inline std::string cache_dir() {
    std::string xdg = get_env("XDG_CACHE_HOME");
    if (!xdg.empty()) return xdg + "/xe-serve";
    const std::string home = home_dir();
    if (home.empty()) return std::string();
    return home + "/.cache/xe-serve";
}

// Directory for pidfiles and spawn logs: $XDG_RUNTIME_DIR or /tmp, then xe-serve.
inline std::string runtime_dir() {
    const std::string xdg = get_env("XDG_RUNTIME_DIR");
    return (xdg.empty() ? std::string("/tmp") : xdg) + "/xe-serve";
}

inline std::string temp_dir() {
    std::string v = get_env("TMPDIR");
    return v.empty() ? std::string("/tmp") : v;
}

inline bool make_dirs(const std::string& p) {
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return !ec;
}

// Creates a directory that only the current user may enter (pidfiles, logs).
inline bool make_dirs_private(const std::string& p) {
    if (!make_dirs(p)) return false;
    ::chmod(p.c_str(), 0700);
    return true;
}

inline bool replace_file(const std::string& src, const std::string& dst) {
    return ::rename(src.c_str(), dst.c_str()) == 0;
}

// -------------------------------------------------------------------------------------------
// Shell snippets (POSIX sh)
// -------------------------------------------------------------------------------------------
inline std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

inline std::string shell_unset_cmd(const std::string& var) { return "unset " + var + "\n"; }

inline std::string shell_set_cmd(const std::string& var, const std::string& value) {
    return "export " + var + "=" + shell_quote(value) + "\n";
}

// How the interactive shell re-enters the generated command.
inline const char* shell_eval_hint() { return "eval \"$(xe-serve env openai --port 8000)\""; }

} // namespace xep

#else
// =============================================================================================
// Win32 (MSVC)
// =============================================================================================
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <direct.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// POSIX type aliases used throughout the sources.
#ifndef _SSIZE_T_DEFINED
using ssize_t = SSIZE_T;
#define _SSIZE_T_DEFINED
#endif
#ifndef _PID_T_DEFINED
using pid_t = int;
#define _PID_T_DEFINED
#endif

// Winsock spells the shutdown modes differently and has no MSG_NOSIGNAL / POLLRDHUP /
// MSG_DONTWAIT. Define the POSIX names so the call sites stay readable.
#ifndef SHUT_RD
#define SHUT_RD SD_RECEIVE
#define SHUT_WR SD_SEND
#define SHUT_RDWR SD_BOTH
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_DONTWAIT
#define MSG_DONTWAIT 0
#endif
#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif

namespace xep {

using sock_t = intptr_t;
using fd_t = intptr_t;

constexpr sock_t kInvalidSock = (sock_t)-1;
constexpr fd_t kInvalidFd = (fd_t)-1;

constexpr char kPathSep = '\\';
// Name of this executable as it appears on disk.
constexpr const char* kExeName = "xe-serve.exe";
constexpr const char* kStderrToNull = " 2>NUL";
constexpr const char* kExecPrefix = "&";
// Advice printed when a table could not be pinned in RAM.
constexpr const char* kMlockHint = "raise the process working-set limit for mlock=yes";

// -------------------------------------------------------------------------------------------
// Errors
// -------------------------------------------------------------------------------------------
inline int wsa_to_errno(int e) {
    switch (e) {
        case WSAEINTR: return EINTR;
        case WSAEINPROGRESS: return EINPROGRESS;
        case WSAEWOULDBLOCK: return EAGAIN;
        case WSAEINVAL: return EINVAL;
        case WSAECONNRESET: return ECONNRESET;
        case WSAECONNABORTED: return ECONNABORTED;
        case WSAENOTCONN: return ENOTCONN;
        case WSAEADDRINUSE: return EADDRINUSE;
        case WSAEADDRNOTAVAIL: return EADDRNOTAVAIL;
        case WSAETIMEDOUT: return ETIMEDOUT;
        case WSAENETUNREACH: return ENETUNREACH;
        case WSAECONNREFUSED: return ECONNREFUSED;
        case WSAENOBUFS: return ENOBUFS;
        default: return EIO;
    }
}

inline int set_wsa_errno(int e) { errno = wsa_to_errno(e); return -1; }
inline int set_wsa_errno() { return set_wsa_errno((int)WSAGetLastError()); }

inline int win_to_errno(DWORD e) {
    switch (e) {
        case ERROR_INVALID_PARAMETER: return EINVAL;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY: return ENOMEM;
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND: return ENOENT;
        case ERROR_ACCESS_DENIED: return EACCES;
        case ERROR_HANDLE_DISK_FULL: return ENOSPC;
        default: return EIO;
    }
}

// -------------------------------------------------------------------------------------------
// Winsock
// -------------------------------------------------------------------------------------------
inline bool net_init() {
    static const bool ok = [] {
        WSADATA w{};
        return WSAStartup(MAKEWORD(2, 2), &w) == 0;
    }();
    return ok;
}

struct pollfd {
    sock_t fd = kInvalidSock;
    short events = 0;
    short revents = 0;
};

inline sock_t net_socket(int af, int type, int proto) {
    net_init();
    SOCKET s = ::socket(af, type, proto);
    if (s == INVALID_SOCKET) return set_wsa_errno(), kInvalidSock;
    return (sock_t)s;
}

inline int net_bind(sock_t fd, const sockaddr* addr, int len) {
    if (::bind((SOCKET)fd, addr, len) == SOCKET_ERROR) return set_wsa_errno();
    return 0;
}

inline int net_listen(sock_t fd, int backlog) {
    if (::listen((SOCKET)fd, backlog) == SOCKET_ERROR) return set_wsa_errno();
    return 0;
}

inline sock_t net_accept(sock_t fd, sockaddr* addr, int* len) {
    SOCKET s = ::accept((SOCKET)fd, addr, len);
    if (s == INVALID_SOCKET) return set_wsa_errno(), kInvalidSock;
    return (sock_t)s;
}

inline int net_connect(sock_t fd, const sockaddr* addr, int len) {
    if (::connect((SOCKET)fd, addr, len) == SOCKET_ERROR) return set_wsa_errno();
    return 0;
}

inline long long net_send(sock_t fd, const void* buf, size_t n, int flags) {
    if (n > (size_t)INT_MAX) n = (size_t)INT_MAX;
    int r = ::send((SOCKET)fd, static_cast<const char*>(buf), (int)n, flags);
    if (r == SOCKET_ERROR) return set_wsa_errno();
    return r;
}

inline long long net_recv(sock_t fd, void* buf, size_t n, int flags) {
    if (n > (size_t)INT_MAX) n = (size_t)INT_MAX;
    int r = ::recv((SOCKET)fd, static_cast<char*>(buf), (int)n, flags);
    if (r == SOCKET_ERROR) return set_wsa_errno();
    return r;
}

// Emulates MSG_DONTWAIT: the Winsock send has no non-blocking flag, so flip the socket to
// non-blocking for this call and restore it afterwards. Callers serialize sends (the SSE
// heartbeat holds its mutex across the timer's send and the worker's frame write).
inline long long net_send_nb(sock_t fd, const void* buf, size_t n, int flags) {
    SOCKET s = (SOCKET)fd;
    u_long nb = 1, blk = 0;
    if (::ioctlsocket(s, FIONBIO, &nb) != 0) return set_wsa_errno();
    if (n > (size_t)INT_MAX) n = (size_t)INT_MAX;
    int r = ::send(s, static_cast<const char*>(buf), (int)n, flags);
    const int err = (r == SOCKET_ERROR) ? (int)WSAGetLastError() : 0;
    ::ioctlsocket(s, FIONBIO, &blk);
    if (r == SOCKET_ERROR) return set_wsa_errno(err);
    return r;
}

inline int net_set_nonblocking(sock_t fd, bool on) {
    u_long mode = on ? 1u : 0u;
    if (::ioctlsocket((SOCKET)fd, FIONBIO, &mode) != 0) return set_wsa_errno();
    return 0;
}

inline int net_poll(pollfd* fds, int nfds, int timeout_ms) {
    if (nfds <= 0) return 0;
    std::vector<WSAPOLLFD> tmp((size_t)nfds);
    for (int i = 0; i < nfds; ++i) {
        tmp[(size_t)i].fd = (SOCKET)fds[i].fd;
        tmp[(size_t)i].events = fds[i].events;
        tmp[(size_t)i].revents = 0;
    }
    const int r = WSAPoll(tmp.data(), (ULONG)nfds, timeout_ms);
    const int err = (r == SOCKET_ERROR) ? (int)WSAGetLastError() : 0;
    for (int i = 0; i < nfds; ++i) fds[i].revents = tmp[(size_t)i].revents;
    if (r == SOCKET_ERROR) return set_wsa_errno(err);
    return r;
}

inline int net_shutdown(sock_t fd, int how) {
    if (::shutdown((SOCKET)fd, how) == SOCKET_ERROR) return set_wsa_errno();
    return 0;
}

inline int net_close(sock_t fd) {
    if (::closesocket((SOCKET)fd) == SOCKET_ERROR) return set_wsa_errno();
    return 0;
}

inline int net_set_int_opt(sock_t fd, int level, int opt, int val) {
    if (::setsockopt((SOCKET)fd, level, opt, reinterpret_cast<const char*>(&val), (int)sizeof(val)) == SOCKET_ERROR)
        return set_wsa_errno();
    return 0;
}

// Winsock timeout options take a DWORD of milliseconds, not a timeval.
inline int net_set_timeout(sock_t fd, int opt, int ms) {
    DWORD t = (DWORD)std::max(0, ms);
    if (::setsockopt((SOCKET)fd, SOL_SOCKET, opt, reinterpret_cast<const char*>(&t), (int)sizeof(t)) == SOCKET_ERROR)
        return set_wsa_errno();
    return 0;
}

inline int net_get_int_opt(sock_t fd, int level, int opt, int* out) {
    int len = (int)sizeof(*out);
    if (::getsockopt((SOCKET)fd, level, opt, reinterpret_cast<char*>(out), &len) == SOCKET_ERROR)
        return set_wsa_errno();
    return 0;
}

inline int net_pton_v4(const char* text, in_addr* out) { return InetPtonA(AF_INET, text, out); }

// -------------------------------------------------------------------------------------------
// Files: positional reads on overlapped handles, read-only mappings
// -------------------------------------------------------------------------------------------
inline fd_t file_open_read(const char* path, bool direct = false) {
    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (direct) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = ::CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) return (errno = win_to_errno(::GetLastError())), kInvalidFd;
    return (fd_t)(intptr_t)h;
}

inline void file_close(fd_t fd) {
    if (fd != kInvalidFd) ::CloseHandle((HANDLE)fd);
}

// One manual-reset event per thread. Overlapped reads on a shared file handle must use a
// distinct event per operation; per-thread reuse keeps the hot NVMe gather path allocation-free.
inline HANDLE pread_event() {
    thread_local HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    return ev;
}

// Thread-safe positional read. Returns bytes read (short at EOF) or -1 with errno set.
inline long long file_pread(fd_t fd, void* buf, size_t n, uint64_t off) {
    if (fd == kInvalidFd) { errno = EBADF; return -1; }
    if (n == 0) return 0;
    HANDLE h = (HANDLE)fd;
    size_t done = 0;
    while (done < n) {
        const size_t remain = n - done;
        const DWORD chunk = (DWORD)std::min<size_t>(remain, 1u << 30);
        OVERLAPPED ov{};
        const uint64_t o = off + done;
        ov.Offset = (DWORD)(o & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(o >> 32);
        HANDLE ev = pread_event();
        if (ev) ::ResetEvent(ev);
        ov.hEvent = ev;
        DWORD got = 0;
        if (!::ReadFile(h, static_cast<char*>(buf) + done, chunk, &got, &ov)) {
            const DWORD e = ::GetLastError();
            if (e == ERROR_IO_PENDING) {
                if (!::GetOverlappedResult(h, &ov, &got, TRUE)) {
                    const DWORD e2 = ::GetLastError();
                    if (e2 == ERROR_HANDLE_EOF) return (long long)done;
                    errno = win_to_errno(e2);
                    return done > 0 ? (long long)done : -1;
                }
            } else {
                if (e == ERROR_HANDLE_EOF) return (long long)done;
                errno = win_to_errno(e);
                return done > 0 ? (long long)done : -1;
            }
        }
        done += got;
        if (got < chunk) return (long long)done; // EOF
    }
    return (long long)done;
}

inline bool file_size(fd_t fd, uint64_t& out) {
    LARGE_INTEGER li{};
    if (fd == kInvalidFd || !::GetFileSizeEx((HANDLE)fd, &li)) return false;
    out = (uint64_t)li.QuadPart;
    return true;
}

inline void* file_mmap_read(fd_t fd, size_t size) {
    HANDLE mapping = ::CreateFileMappingA((HANDLE)fd, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) return nullptr;
    void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size);
    ::CloseHandle(mapping); // the mapped view keeps the section alive
    return view;
}

inline void file_munmap(void* p, size_t /*size*/) {
    if (p != nullptr) ::UnmapViewOfFile(p);
}

// Windows has no per-file page-cache eviction hint. Buffered reads may stay resident until
// memory pressure; FILE_FLAG_NO_BUFFERING handles the hard-capped-RAM paths.
inline void file_fadvise_dontneed(fd_t /*fd*/, uint64_t /*off*/, size_t /*n*/) {}

// No madvise equivalent; mapping hints are advisory only.
inline void file_advise_sequential(void* /*p*/, size_t /*size*/) {}
inline void file_advise_random(void* /*p*/, size_t /*size*/) {}
inline void file_advise_willneed(void* /*p*/, size_t /*size*/) {}
inline void file_advise_hugepage(void* /*p*/, size_t /*size*/) {}
inline void file_evict_pages(void* /*p*/, size_t /*size*/) {}

// -------------------------------------------------------------------------------------------
// Memory
// -------------------------------------------------------------------------------------------
inline int mem_lock(void* p, size_t n) {
    return ::VirtualLock(p, n) ? 0 : -1;
}
inline int mem_unlock(void* p, size_t n) {
    return ::VirtualUnlock(p, n) ? 0 : -1;
}

// VirtualLock is bounded by the process working-set quota, so a large table usually stays
// unpinned and the caller runs demand-paged. limit_gib_out is always -1 (no byte limit).
inline bool mem_lock_range(void* p, size_t n, double* limit_gib_out = nullptr) {
    if (limit_gib_out) *limit_gib_out = -1.0;
    return ::VirtualLock(p, n) != 0;
}

// 4 KiB-aligned allocation that must be released with aligned_free.
inline int aligned_alloc_ptr(void** out, size_t align, size_t size) {
    void* p = ::_aligned_malloc(size == 0 ? 1 : size, align);
    *out = p;
    return p != nullptr ? 0 : ENOMEM;
}
inline void aligned_free(void* p) { ::_aligned_free(p); }

inline size_t mem_available_bytes() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!::GlobalMemoryStatusEx(&m)) return 0;
    return (size_t)m.ullAvailPhys;
}

// -------------------------------------------------------------------------------------------
// Processes
// -------------------------------------------------------------------------------------------
inline std::string self_exe_path() {
    std::vector<char> buf(1024);
    for (;;) {
        DWORD n = ::GetModuleFileNameA(nullptr, buf.data(), (DWORD)buf.size());
        if (n == 0) return kExeName;
        if (n < buf.size() - 1) return std::string(buf.data(), n);
        buf.resize(buf.size() * 2);
    }
}

inline int self_pid() { return (int)::GetCurrentProcessId(); }

inline bool process_alive(pid_t pid) {
    if (pid <= 0) return false;
    HANDLE h = ::OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (h == nullptr) return false;
    const DWORD r = ::WaitForSingleObject(h, 0);
    ::CloseHandle(h);
    return r == WAIT_TIMEOUT;
}

inline bool process_terminate(pid_t pid) {
    if (pid <= 0) return false;
    HANDLE h = ::OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)pid);
    if (h == nullptr) return false;
    const BOOL ok = ::TerminateProcess(h, 1);
    ::CloseHandle(h);
    return ok != 0;
}

inline bool process_image_contains(pid_t pid, const char* needle) {
    if (pid <= 0) return false;
    HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (h == nullptr) return false;
    std::vector<char> buf(4096);
    DWORD sz = (DWORD)buf.size();
    const BOOL ok = ::QueryFullProcessImageNameA(h, 0, buf.data(), &sz);
    ::CloseHandle(h);
    if (!ok) return false;
    return std::string(buf.data(), (size_t)sz).find(needle) != std::string::npos;
}

// Quote one argv element for the Windows command line.
inline std::string win_quote(const std::string& s) {
    if (!s.empty() && s.find_first_of(" \t\n\v\"") == std::string::npos) return s;
    std::string r = "\"";
    for (auto it = s.begin();;) {
        size_t bs = 0;
        while (it != s.end() && *it == '\\') { ++it; ++bs; }
        if (it == s.end()) { r.append(bs * 2, '\\'); break; }
        if (*it == '"') { r.append(bs * 2 + 1, '\\'); r.push_back('"'); }
        else { r.append(bs, '\\'); r.push_back(*it); }
    }
    r.push_back('"');
    return r;
}

inline std::string build_command_line(const std::vector<std::string>& args) {
    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) cmd.push_back(' ');
        cmd += win_quote(args[i]);
    }
    return cmd;
}

// Runs a program and waits for it. Falls back to cmd.exe for .cmd/.bat shims (npm-installed
// harnesses and CLIs). Returns the exit code, or 127 when the program cannot be started.
inline int exec_wait(const std::vector<std::string>& args, bool inherit_io = true) {
    if (args.empty()) return 2;
    const std::string cmd = build_command_line(args);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    const DWORD flags = inherit_io ? 0 : CREATE_NO_WINDOW;

    std::vector<char> buf(cmd.begin(), cmd.end());
    buf.push_back('\0');
    BOOL ok = ::CreateProcessA(nullptr, buf.data(), nullptr, nullptr, inherit_io ? TRUE : FALSE,
                               flags, nullptr, nullptr, &si, &pi);
    if (!ok) {
        const std::string line = "cmd.exe /d /s /c \"" + cmd + "\"";
        std::vector<char> b2(line.begin(), line.end());
        b2.push_back('\0');
        ok = ::CreateProcessA(nullptr, b2.data(), nullptr, nullptr, inherit_io ? TRUE : FALSE,
                              flags, nullptr, nullptr, &si, &pi);
        if (!ok) return 127;
    }
    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    ::GetExitCodeProcess(pi.hProcess, &code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return (int)code;
}

// Starts a program detached with stdin from NUL and stdout/stderr appended to `log_path`.
// Returns the child pid, or -1 on failure.
inline pid_t spawn_detached(const std::vector<std::string>& args, const std::string& log_path) {
    if (args.empty()) return -1;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE log = ::CreateFileA(log_path.c_str(), FILE_APPEND_DATA | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE nul = ::CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                               OPEN_EXISTING, 0, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags |= STARTF_USESTDHANDLES;
    si.hStdInput = (nul != INVALID_HANDLE_VALUE) ? nul : nullptr;
    si.hStdOutput = (log != INVALID_HANDLE_VALUE) ? log : nullptr;
    si.hStdError = (log != INVALID_HANDLE_VALUE) ? log : nullptr;

    const std::string cmd = build_command_line(args);
    std::vector<char> buf(cmd.begin(), cmd.end());
    buf.push_back('\0');
    PROCESS_INFORMATION pi{};
    std::vector<char> line_buf;
    BOOL ok = ::CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE,
                               DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    if (!ok) {
        const std::string line = "cmd.exe /d /s /c \"" + cmd + "\"";
        line_buf.assign(line.begin(), line.end());
        line_buf.push_back('\0');
        ok = ::CreateProcessA(nullptr, line_buf.data(), nullptr, nullptr, TRUE,
                              DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    }
    if (nul != INVALID_HANDLE_VALUE) ::CloseHandle(nul);
    if (log != INVALID_HANDLE_VALUE) ::CloseHandle(log);
    if (!ok) return -1;
    const pid_t pid = (pid_t)pi.dwProcessId;
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return pid;
}

inline std::FILE* pipe_open(const char* cmd) { return ::_popen(cmd, "r"); }
inline int pipe_close(std::FILE* fp) { return ::_pclose(fp); }

// -------------------------------------------------------------------------------------------
// Environment & paths
// -------------------------------------------------------------------------------------------
inline void set_env(const char* name, const char* value) { ::_putenv_s(name, value); }
inline void unset_env(const char* name) { ::_putenv_s(name, ""); }

inline std::string get_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

inline std::string home_dir() {
    std::string h = get_env("USERPROFILE");
    if (!h.empty()) return h;
    std::string d = get_env("HOMEDRIVE");
    std::string p = get_env("HOMEPATH");
    if (!d.empty() || !p.empty()) return d + p;
    return ".";
}

inline std::string local_appdata() {
    std::string v = get_env("LOCALAPPDATA");
    if (!v.empty()) return v;
    return home_dir() + "\\AppData\\Local";
}

inline std::string cache_dir() { return local_appdata() + "\\xe-serve\\cache"; }

inline std::string runtime_dir() { return local_appdata() + "\\xe-serve"; }

inline std::string temp_dir() {
    std::string v = get_env("TEMP");
    if (v.empty()) v = get_env("TMP");
    return v.empty() ? std::string("C:\\Windows\\Temp") : v;
}

inline bool make_dirs(const std::string& p) {
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return !ec;
}

// Windows replaces directory permissions with ACLs; the user profile is already private.
inline bool make_dirs_private(const std::string& p) { return make_dirs(p); }

inline bool replace_file(const std::string& src, const std::string& dst) {
    return ::MoveFileExA(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

// -------------------------------------------------------------------------------------------
// Shell snippets (PowerShell)
// -------------------------------------------------------------------------------------------
// Single-quoted PowerShell literal ('' escapes the quote inside a '' string).
inline std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

inline std::string shell_unset_cmd(const std::string& var) {
    return "Remove-Item Env:" + var + " -ErrorAction SilentlyContinue\n";
}

inline std::string shell_set_cmd(const std::string& var, const std::string& value) {
    return "$env:" + var + " = " + shell_quote(value) + "\n";
}

// How the interactive shell re-enters the generated command.
inline const char* shell_eval_hint() {
    return "xe-serve env openai --port 8000 | Out-String | Invoke-Expression";
}

} // namespace xep

#endif // _WIN32
