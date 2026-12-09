// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "safetensors.hpp"
#include "json_mini.hpp"
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif
#include "platform.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace xe2 {

namespace {
size_t dtype_itemsize(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

#ifndef XE_SAFETENSORS_CPU_ONLY
constexpr size_t kIoAlign = 4096;

size_t align_up_io(size_t v) {
    return (v + kIoAlign - 1) / kIoAlign * kIoAlign;
}

void buffered_pread_exact(xep::fd_t fd, uint64_t off, uint8_t* dst, size_t bytes) {
    size_t pos = 0;
    while (pos < bytes) {
        const long long n = xep::file_pread(fd, dst + pos, bytes - pos, off + pos);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("safetensors pread failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        pos += (size_t)n;
    }
    if (pos < bytes) {
        throw std::runtime_error("short safetensors pread: got " + std::to_string(pos) +
                                 " of " + std::to_string(bytes) + " bytes");
    }
    if (bytes != 0) xep::file_fadvise_dontneed(fd, off, bytes);
}

void stream_pread_range_exact(xep::fd_t fd_dir, xep::fd_t fd_buf, uint64_t file_off, size_t nbytes,
                              uint8_t* aligned_buf, size_t aligned_buf_cap,
                              size_t& out_skew, bool& direct_ok) {
    out_skew = 0;
    if (nbytes == 0) return;
    if (aligned_buf == nullptr || aligned_buf_cap < align_up_io(nbytes + kIoAlign - 1)) {
        throw std::invalid_argument("H2DStream: aligned staging buffer is too small");
    }
    const size_t skew0 = (size_t)(file_off % kIoAlign);
    const size_t min_bytes = skew0 + nbytes;
    const size_t len = align_up_io(min_bytes);
    const uint64_t base = file_off - skew0;

    if (!direct_ok || fd_dir == xep::kInvalidFd) {
        if (fd_buf == xep::kInvalidFd) throw std::runtime_error("H2DStream: no buffered file descriptor");
        buffered_pread_exact(fd_buf, file_off, aligned_buf, nbytes);
        return;
    }

    out_skew = skew0;
    size_t got = 0;
    bool fallback_buf = false;
    while (got < min_bytes) {
        if (got > 0 && ((got % kIoAlign) != 0 || ((len - got) % kIoAlign) != 0)) {
            if (fd_buf == xep::kInvalidFd) break;
            fallback_buf = true;
            break;
        }
        const long long n = xep::file_pread(fd_dir, aligned_buf + got, len - got, base + got);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EFAULT && fd_buf != xep::kInvalidFd) {
                direct_ok = false;
                buffered_pread_exact(fd_buf, file_off, aligned_buf, nbytes);
                out_skew = 0;
                return;
            }
            if (errno == EINVAL && fd_buf != xep::kInvalidFd) {
                fallback_buf = true;
                break;
            }
            throw std::runtime_error(std::string("safetensors O_DIRECT pread failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    if (fallback_buf) {
        const size_t start_pos = std::max(got, skew0);
        size_t pos = start_pos;
        while (pos < min_bytes) {
            const long long n = xep::file_pread(fd_buf, aligned_buf + pos, min_bytes - pos, base + pos);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("safetensors buffered pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos > start_pos) {
            xep::file_fadvise_dontneed(fd_buf, base + start_pos, pos - start_pos);
        }
        got = pos;
    }
    if (got < min_bytes) {
        throw std::runtime_error("short safetensors streaming pread: got " + std::to_string(got) +
                                 " of " + std::to_string(min_bytes) + " bytes");
    }
}
#endif // XE_SAFETENSORS_CPU_ONLY
} // namespace

#ifndef XE_SAFETENSORS_CPU_ONLY
SafetensorsStore::H2DStream::H2DStream(L0Runtime& l0) : l0_(l0) {}

SafetensorsStore::H2DStream::~H2DStream() noexcept {
    bool synced = true;
    if (stage_[0] != nullptr || stage_[1] != nullptr) {
        try { l0_.sync(); } catch (...) { synced = false; }
    }
    if (synced) {
        for (int b = 0; b < 2; ++b) {
            if (!stage_[b]) continue;
            try {
                if (imported_[b]) l0_.free_imported_host(stage_[b], kStageCap);
                else l0_.free_host(stage_[b]);
            } catch (...) {}
        }
    }
    for (auto& kv : fds_) {
        if (kv.second.dir != xep::kInvalidFd) xep::file_close(kv.second.dir);
        if (kv.second.buf != xep::kInvalidFd) xep::file_close(kv.second.buf);
    }
}

void SafetensorsStore::H2DStream::ensure_stage() {
    if (stage_[0] != nullptr && stage_[1] != nullptr) return;
    for (int b = 0; b < 2; ++b) {
        if (stage_[b] != nullptr) continue;
        try {
            stage_[b] = static_cast<uint8_t*>(l0_.alloc_imported_host(kStageCap));
            imported_[b] = stage_[b] != nullptr;
            if (!stage_[b]) stage_[b] = static_cast<uint8_t*>(l0_.alloc_host(kStageCap, kIoAlign));
        } catch (...) {
            for (int k = 0; k < b; ++k) {
                if (!stage_[k]) continue;
                try {
                    if (imported_[k]) l0_.free_imported_host(stage_[k], kStageCap);
                    else l0_.free_host(stage_[k]);
                } catch (...) {}
                stage_[k] = nullptr;
            }
            throw;
        }
    }
}

const SafetensorsStore::H2DStream::Fds&
SafetensorsStore::H2DStream::fds_for(const SafetensorsStore& st, uint32_t file_idx) {
    const std::string& path = st.file_path(file_idx);
    auto it = fds_.find(path);
    if (it != fds_.end()) return it->second;
    Fds f;
    f.buf = xep::file_open_read(path.c_str(), /*direct=*/false);
    if (f.buf == xep::kInvalidFd) {
        throw std::runtime_error("H2DStream: cannot open " + path + ": " + std::strerror(errno));
    }
    f.dir = xep::file_open_read(path.c_str(), /*direct=*/true);
    try {
        auto inserted = fds_.emplace(path, f);
        if (!inserted.second) throw std::logic_error("H2DStream: duplicate shard fd cache entry");
        return inserted.first->second;
    } catch (...) {
        if (f.dir != xep::kInvalidFd) xep::file_close(f.dir);
        xep::file_close(f.buf);
        throw;
    }
}

void SafetensorsStore::H2DStream::upload(const SafetensorsStore& st, const TensorView& tv, void* dst_dev) {
    if (tv.nbytes == 0) return;
    if (dst_dev == nullptr) throw std::invalid_argument("H2DStream::upload: null destination");
    if (tv.file_idx >= st.num_files()) {
        throw std::runtime_error("H2DStream::upload: tensor file index out of range");
    }
    const auto& mf = st.files_.at(tv.file_idx);
    if (tv.file_off > mf.size || tv.nbytes > mf.size - tv.file_off) {
        throw std::runtime_error("H2DStream::upload: tensor byte range exceeds its shard");
    }
    if (tv.nbytes < kMinStreamBytes) {
        l0_.h2d(dst_dev, tv.data, tv.nbytes);
        l0_.sync();
        return;
    }

    ensure_stage();
    const Fds& f = fds_for(st, tv.file_idx);
    size_t done = 0;
    int bank = 0;
    while (done < tv.nbytes) {
        const size_t len = std::min(kChunkBytes, tv.nbytes - done);
        size_t skew = 0;
        stream_pread_range_exact(f.dir, f.buf, tv.file_off + done, len,
                                 stage_[bank], kStageCap, skew, direct_ok_);
        if (done != 0) l0_.sync();
        l0_.h2d(static_cast<uint8_t*>(dst_dev) + done, stage_[bank] + skew, len);
        done += len;
        bank ^= 1;
    }
    l0_.sync();
}

void SafetensorsStore::h2d_from_tensor(L0Runtime& l0, const TensorView& tv, void* dst_dev) const {
    H2DStream stream(l0);
    stream.upload(*this, tv, dst_dev);
}

#endif // XE_SAFETENSORS_CPU_ONLY

void SafetensorsStore::read_tensor(const TensorView& tv, void* dst_host) const {
    if (tv.nbytes == 0) return;
    if (dst_host == nullptr) throw std::invalid_argument("read_tensor: null destination");
    if (tv.file_idx >= files_.size()) throw std::runtime_error("read_tensor: tensor file index out of range");
    const auto& mf = files_.at(tv.file_idx);
    if (tv.file_off > mf.size || tv.nbytes > mf.size - tv.file_off) {
        throw std::runtime_error("read_tensor: tensor byte range exceeds its shard");
    }
    uint8_t* dst = static_cast<uint8_t*>(dst_host);
    size_t done = 0;
    while (done < tv.nbytes) {
        const size_t len = std::min(H2DStream::kChunkBytes, tv.nbytes - done);
        size_t pos = 0;
        while (pos < len) {
            const long long n = xep::file_pread(mf.fd, dst + done + pos, len - pos, tv.file_off + done + pos);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("read_tensor pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos < len) {
            throw std::runtime_error("short read_tensor pread: got " + std::to_string(done + pos) +
                                     " of " + std::to_string(tv.nbytes) + " bytes");
        }
        xep::file_fadvise_dontneed(mf.fd, tv.file_off + done, len);
        done += len;
    }
}

SafetensorsStore::~SafetensorsStore() { close_all(); }

void SafetensorsStore::drop_pages() const {
    for (auto& mf : files_) {
        if (mf.base) xep::file_evict_pages(mf.base, mf.size);
    }
}

void SafetensorsStore::close_all() {
    const bool evict = (std::getenv("XE_EVICT_WEIGHTS") != nullptr);
    for (auto& mf : files_) {
        if (mf.base) {
            if (evict) xep::file_evict_pages(mf.base, mf.size);
            xep::file_munmap(mf.base, mf.size);
        }
        if (mf.fd != xep::kInvalidFd) {
            if (evict) xep::file_fadvise_dontneed(mf.fd, 0, 0);
            xep::file_close(mf.fd);
        }
    }
    files_.clear();
    tensors_.clear();
}

void SafetensorsStore::open_dir(const std::string& model_dir) {
    close_all();
    std::vector<std::string> shards;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream idx_in(index_path);
    if (idx_in) {
        std::string txt((std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
        JsonVal j = JsonParser::parse(txt);
        std::set<std::string> uniq;
        for (const auto& kv : j.at("weight_map").obj) {
            uniq.insert(kv.second.as_str());
        }
        for (const auto& s : uniq) shards.push_back(model_dir + "/" + s);
    } else {
        shards.push_back(model_dir + "/model.safetensors");
    }

    for (const auto& path : shards) open_file(path);
}

void SafetensorsStore::open_file(const std::string& path) {
    {
        xep::fd_t fd = xep::file_open_read(path.c_str(), /*direct=*/false);
        if (fd == xep::kInvalidFd) throw std::runtime_error("Cannot open safetensors shard: " + path);
        uint64_t file_sz = 0;
        if (!xep::file_size(fd, file_sz)) { xep::file_close(fd); throw std::runtime_error("file size failed: " + path); }
        if (file_sz < 8) { xep::file_close(fd); throw std::runtime_error("Truncated safetensors (<8 B): " + path); }
        size_t fsz = (size_t)file_sz;
        void* base = xep::file_mmap_read(fd, fsz);
        if (base == nullptr) { xep::file_close(fd); throw std::runtime_error("mmap failed: " + path); }
        xep::file_advise_sequential(base, fsz);
        files_.push_back({path, fd, base, fsz});

        const uint8_t* ptr = static_cast<const uint8_t*>(base);
        uint64_t hlen = 0;
        std::memcpy(&hlen, ptr, 8);
        if (hlen > fsz - 8) {
            throw std::runtime_error("Corrupt safetensors header length in " + path);
        }
        JsonVal hdr = JsonParser::parse(reinterpret_cast<const char*>(ptr + 8), (size_t)hlen);
        if (hdr.type != JsonVal::Object) {
            throw std::runtime_error("safetensors header is not a JSON object in " + path);
        }
        const uint8_t* data_base = ptr + 8 + hlen;
        const uint64_t data_sz = (uint64_t)(fsz - 8 - hlen);

        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const auto& info = kv.second;
            if (info.type != JsonVal::Object) {
                throw std::runtime_error("safetensors tensor entry is not a JSON object: " + kv.first);
            }
            // Fail closed on field types. JsonVal::as_int()/as_str() coerce (a string or a fraction becomes a
            // number, a non-string dtype becomes ""), which would turn a structurally invalid header into an
            // accepted tensor with invented dimensions.
            const JsonVal& dtv = info.at("dtype");
            if (dtv.type != JsonVal::String || dtv.str.empty()) {
                throw std::runtime_error("safetensors tensor '" + kv.first + "' has a non-string or empty dtype");
            }
            TensorView tv;
            tv.dtype = dtv.str;
            size_t item_sz = dtype_itemsize(tv.dtype);

            const JsonVal& shp = info.at("shape");
            if (shp.type != JsonVal::Array) {
                throw std::runtime_error("safetensors tensor '" + kv.first + "' shape is not an array");
            }
            size_t numel = 1;
            for (const auto& d : shp.arr) {
                int64_t dim = d.req_int("shape of " + kv.first);
                if (dim < 0) throw std::runtime_error("Negative shape dim in tensor: " + kv.first);
                if (dim > 0 && numel > std::numeric_limits<size_t>::max() / (size_t)dim) {
                    throw std::runtime_error("Shape overflow in tensor: " + kv.first);
                }
                numel *= (size_t)dim;
                tv.shape.push_back(dim);
            }
            if (numel > std::numeric_limits<size_t>::max() / item_sz) {
                throw std::runtime_error("Byte size overflow in tensor: " + kv.first);
            }
            size_t expected_bytes = numel * item_sz;

            const auto& offs = info.at("data_offsets");
            if (offs.type != JsonVal::Array || offs.arr.size() != 2) {
                throw std::runtime_error("Invalid data_offsets array size in tensor: " + kv.first);
            }
            int64_t off0_s = offs.arr[0].req_int("data_offsets[0] of " + kv.first);
            int64_t off1_s = offs.arr[1].req_int("data_offsets[1] of " + kv.first);
            if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > data_sz) {
                throw std::runtime_error("Out-of-bounds data_offsets in tensor: " + kv.first);
            }
            uint64_t off0 = (uint64_t)off0_s;
            uint64_t off1 = (uint64_t)off1_s;
            tv.data = data_base + off0;
            tv.nbytes = (size_t)(off1 - off0);
            tv.file_idx = (uint32_t)(files_.size() - 1);
            tv.file_off = 8 + hlen + off0;
            if (tv.nbytes != expected_bytes) {
                throw std::runtime_error("Byte size mismatch in tensor " + kv.first +
                                         ": offsets=" + std::to_string(tv.nbytes) +
                                         " expected=" + std::to_string(expected_bytes));
            }
            auto [it, inserted] = tensors_.emplace(kv.first, std::move(tv));
            if (!inserted) {
                throw std::runtime_error("Duplicate tensor across shards: " + kv.first);
            }
        }
    }
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
    return it->second;
}

} // namespace xe2
