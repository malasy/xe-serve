// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <algorithm>
#include "l0_runtime.hpp"
#include "env_num.hpp"
#include "vram_reserve.hpp"
#include "spin_wait.hpp"
#include "platform.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

namespace xe2 {

void L0Runtime::list_devices() {
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Check that Intel compute runtime (intel-level-zero-gpu) is installed and your user can access /dev/dri/renderD* "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        std::printf("No Level Zero GPU drivers found.\n");
        return;
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");
    int idx = 0;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_ip_version_ext_t ip_ext{}; ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &ip_ext;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t ip_major = (ip_ext.ipVersion >> 22) & 0x3FFu;
            uint32_t ip_minor = (ip_ext.ipVersion >> 14) & 0xFFu;
            const char* arch = "spirv-jit";
            if ((ip_major == 20 && ip_minor == 1) || (props.deviceId & 0xFFF0u) == 0xE200u || (props.deviceId & 0xFFF0u) == 0xE210u) arch = "bmg_g21";
            else if ((ip_major == 20 && ip_minor == 2) || (props.deviceId & 0xFFF0u) == 0xE220u) arch = "bmg_g31";
            uint64_t vram = 0;
            uint32_t mc = 0;
            zeDeviceGetMemoryProperties(dev, &mc, nullptr);
            if (mc > 0) {
                std::vector<ze_device_memory_properties_t> mp(mc);
                for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                zeDeviceGetMemoryProperties(dev, &mc, mp.data());
                vram = mp[0].totalSize;
            }
            std::printf("  [%d] %s | pci=0x%04x | ip=%u.%u.%u | arch=%s | VRAM=%.2f GiB\n",
                        idx++, props.name, props.deviceId,
                        ip_major, ip_minor, ip_ext.ipVersion & 0x3FFFu,
                        arch, vram / 1073741824.0);
        }
    }
    if (idx == 0) {
        std::printf("No Intel GPU devices found. Check /dev/dri/renderD* permissions (sudo usermod -aG render,video $USER).\n");
    }
}

std::vector<L0Runtime::GpuDeviceInfo> L0Runtime::probe_devices() {
    std::vector<GpuDeviceInfo> out;
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return out;
    uint32_t drv_count = 0;
    if (zeDriverGet(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) return out;
    std::vector<ze_driver_handle_t> drivers(drv_count);
    if (zeDriverGet(&drv_count, drivers.data()) != ZE_RESULT_SUCCESS) return out;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        if (zeDeviceGet(drv, &dc, devs.data()) != ZE_RESULT_SUCCESS) continue;
        for (auto dev : devs) {
            ze_device_ip_version_ext_t ip_ext{};
            ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &ip_ext;
            if (zeDeviceGetProperties(dev, &props) != ZE_RESULT_SUCCESS) continue;
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t ip_major = (ip_ext.ipVersion >> 22) & 0x3FFu;
            uint32_t ip_minor = (ip_ext.ipVersion >> 14) & 0xFFu;
            std::string arch = "spirv-jit";
            if ((ip_major == 20 && ip_minor == 1) || (props.deviceId & 0xFFF0u) == 0xE200u || (props.deviceId & 0xFFF0u) == 0xE210u) arch = "bmg_g21";
            else if ((ip_major == 20 && ip_minor == 2) || (props.deviceId & 0xFFF0u) == 0xE220u) arch = "bmg_g31";
            uint64_t vram = 0;
            uint32_t mc = 0;
            if (zeDeviceGetMemoryProperties(dev, &mc, nullptr) == ZE_RESULT_SUCCESS && mc > 0) {
                std::vector<ze_device_memory_properties_t> mp(mc);
                for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                if (zeDeviceGetMemoryProperties(dev, &mc, mp.data()) == ZE_RESULT_SUCCESS) {
                    vram = mp[0].totalSize;
                }
            }
            out.push_back(GpuDeviceInfo{props.name, vram, props.deviceId, arch});
        }
    }
    return out;
}

bool L0Runtime::can_access_peer(const L0Runtime& a, const L0Runtime& b) {
    if (a.device_ == b.device_) return true;
    ze_bool_t can = 0;
    ze_result_t r = zeDeviceCanAccessPeer(a.device_, b.device_, &can);
    return (r == ZE_RESULT_SUCCESS && can != 0);
}

L0Runtime::L0Runtime(int device_idx, ze_context_handle_t shared_ctx) {
    allow_kernel_spills_ = kernel_spill_override_enabled(std::getenv("XE_ALLOW_KERNEL_SPILLS"));
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Ensure Intel compute runtime (intel-level-zero-gpu) is installed and /dev/dri/renderD* is accessible "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        throw std::runtime_error(
            "No Level Zero GPU drivers found. Install Intel compute runtime (intel-level-zero-gpu) "
            "and ensure your user is in the render/video groups.");
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");

    std::vector<std::pair<ze_driver_handle_t, ze_device_handle_t>> all_gpus;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type == ZE_DEVICE_TYPE_GPU) {
                all_gpus.emplace_back(drv, dev);
            }
        }
    }
    if (all_gpus.empty()) throw std::runtime_error("No Level Zero GPU devices found");
    if (device_idx < 0 || device_idx >= (int)all_gpus.size()) {
        throw std::runtime_error("Invalid device_idx " + std::to_string(device_idx) +
                                 " (found " + std::to_string(all_gpus.size()) + " GPUs)");
    }
    driver_ = all_gpus[device_idx].first;
    device_ = all_gpus[device_idx].second;

    if (const char* up = std::getenv("XE_UNCOMPRESSED")) {
        const std::string v(up);
        if (v == "peer")      uncompressed_policy_ = UncompressedPolicy::Peer;
        else if (v == "all")  uncompressed_policy_ = UncompressedPolicy::All;
        else if (v == "none") uncompressed_policy_ = UncompressedPolicy::None;
        else throw std::runtime_error("XE_UNCOMPRESSED must be peer, all or none (got '" + v + "')");
    }
    {
        uint32_t ext_cnt = 0;
        if (zeDriverGetExtensionProperties(driver_, &ext_cnt, nullptr) == ZE_RESULT_SUCCESS && ext_cnt > 0) {
            std::vector<ze_driver_extension_properties_t> exts(ext_cnt);
            if (zeDriverGetExtensionProperties(driver_, &ext_cnt, exts.data()) == ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < ext_cnt; ++i) {
                    if (std::strcmp(exts[i].name, ZE_MEMORY_COMPRESSION_HINTS_EXT_NAME) == 0) {
                        has_compression_hints_ext_ = true;
                    }
                }
            }
        }
    }

    ze_device_ip_version_ext_t ip_ext{};
    ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
    ze_device_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    props.pNext = &ip_ext;
    ze_check(zeDeviceGetProperties(device_, &props), "zeDeviceGetProperties");
    device_name_ = props.name;
    device_id_ = props.deviceId;
    max_alloc_bytes_ = props.maxMemAllocSize;
    // Level Zero 1.2+: timerResolution is clock frequency in Hz when >= 1e5, else ns/tick
    if (props.timerResolution >= 100000ULL) {
        ts_ns_per_tick_ = 1e9 / static_cast<double>(props.timerResolution);
    } else if (props.timerResolution > 0) {
        ts_ns_per_tick_ = static_cast<double>(props.timerResolution);
    } else {
        ts_ns_per_tick_ = 1.0;
    }
    ts_mask_ = (props.kernelTimestampValidBits >= 64) ? UINT64_MAX : ((1ULL << props.kernelTimestampValidBits) - 1ULL);

    ip_version_ = ip_ext.ipVersion;
    uint32_t ip_major = (ip_version_ >> 22) & 0x3FFu;
    uint32_t ip_minor = (ip_version_ >> 14) & 0xFFu;
    if (ip_major == 20 && ip_minor == 1) {
        arch_tag_ = "bmg_g21"; // Intel Arc Pro B50 / B60 / Arc B580 / B570
    } else if (ip_major == 20 && ip_minor == 2) {
        arch_tag_ = "bmg_g31"; // Intel Arc Pro B65 / B70
    } else if ((device_id_ & 0xFFF0u) == 0xE200u || (device_id_ & 0xFFF0u) == 0xE210u) {
        arch_tag_ = "bmg_g21";
    } else if ((device_id_ & 0xFFF0u) == 0xE220u) {
        arch_tag_ = "bmg_g31";
    } else {
        arch_tag_.clear(); // Unknown Intel Xe stepping -> portable SPIR-V JIT fallback
    }

    uint32_t mem_cnt = 0;
    zeDeviceGetMemoryProperties(device_, &mem_cnt, nullptr);
    if (mem_cnt > 0) {
        std::vector<ze_device_memory_properties_t> mp(mem_cnt);
        for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
        zeDeviceGetMemoryProperties(device_, &mem_cnt, mp.data());
        total_vram_bytes_ = mp[0].totalSize;
    }
    // Strict cap parsing: a set-but-empty or unparsable XE_VRAM_CAP_GIB stops startup instead of silently
    // leaving VRAM uncapped (the old atof() turned "", "abc" and "nan" into 0.0 and "8x" into 8.0, and
    // an out-of-range value such as "1e30" was an out-of-range float->uint64 conversion).
    {
        const double cap_gib = env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, EmptyIs::Error);
        if (cap_gib > 0.0) {
            uint64_t cap_bytes = (uint64_t)(cap_gib * 1073741824.0);
            if (total_vram_bytes_ == 0 || cap_bytes < total_vram_bytes_) {
                total_vram_bytes_ = cap_bytes;
                vram_capped_ = true;
                std::printf("[L0] Device %d: simulated VRAM cap active -> %.2f GiB (hard-enforced)\n",
                            device_idx, total_vram_bytes_ / 1073741824.0);
            }
        }
    }
    std::printf("[L0] Device %d: %s (pci=0x%04x, ip=%u.%u.%u, arch=%s, VRAM=%.2f GiB)\n",
                device_idx, device_name_.c_str(), device_id_,
                (ip_version_ >> 22) & 0x3FFu, (ip_version_ >> 14) & 0xFFu, ip_version_ & 0x3FFFu,
                arch_tag_.empty() ? "spirv-jit" : arch_tag_.c_str(),
                total_vram_bytes_ / 1073741824.0);
    std::printf("[L0] Device %d: uncompressed policy=%s, compression-hints extension=%s\n", device_idx,
                uncompressed_policy_ == UncompressedPolicy::Peer ? "peer" :
                (uncompressed_policy_ == UncompressedPolicy::All ? "all" : "none"),
                has_compression_hints_ext_ ? "yes" : "NO (hint not applied)");

    if (shared_ctx != nullptr) {
        context_ = shared_ctx;
        owns_context_ = false;
    } else {
        ze_context_desc_t cdesc{}; cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ze_check(zeContextCreate(driver_, &cdesc, &context_), "zeContextCreate");
        owns_context_ = true;
    }

    // Pick compute queue group
    uint32_t qg_cnt = 0;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, nullptr), "zeDeviceGetCommandQueueGroupProperties");
    std::vector<ze_command_queue_group_properties_t> qgp(qg_cnt);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, qgp.data()), "zeDeviceGetCommandQueueGroupProperties");
    uint32_t compute_ord = 0;
    for (uint32_t i = 0; i < qg_cnt; ++i) {
        if (qgp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
            compute_ord = i;
            break;
        }
    }

    ze_command_queue_desc_t qdesc{}; qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    compute_ord_ = compute_ord;
    qdesc.ordinal = compute_ord;
    qdesc.index = 0;
    qdesc.flags = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    // Fail-closed: every kernel dependency relies on IN_ORDER execution without explicit barriers!
    qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_check(zeCommandListCreateImmediate(context_, device_, &qdesc, &cmdlist_),
             "zeCommandListCreateImmediate(IN_ORDER required)");
    active_cl_ = cmdlist_;
    // Also create a regular command queue for recorded graph replay!
    ze_command_queue_desc_t rq{}; rq.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    rq.ordinal = compute_ord_;
    rq.index = 0;
    rq.flags = 0;
    rq.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    rq.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_check(zeCommandQueueCreate(context_, device_, &rq, &queue_), "zeCommandQueueCreate");
    if (const char* e = std::getenv("XE_SERVE_TS_PROFILE")) {
        if (e[0] == '1') ts_init(16384);
    }
    if (const char* e = std::getenv("XE_L0_SPIN_SYNC")) spin_sync_ = (e[0] == '1');
}

bool L0Runtime::try_drain_for_teardown() noexcept {
    if (dma_fault_poisoned_) return false;
    bool drained = true;
    if (cmdlist_ && zeCommandListHostSynchronize(cmdlist_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (queue_ && zeCommandQueueSynchronize(queue_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (copy_cl_ && zeCommandListHostSynchronize(copy_cl_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (!drained) dma_fault_poisoned_ = true;
    return drained;
}

L0Runtime::~L0Runtime() {
    if (!try_drain_for_teardown()) {
        std::fprintf(stderr, "[L0] warning: skipping destruction of unconfirmed GPU command lists and buffers after DMA drain fault\n");
        return;
    }
    // Destroy command lists & queues BEFORE kernels, modules, and device memory!
    for (auto ev : ts_events_) zeEventDestroy(ev);
    if (ts_pool_) zeEventPoolDestroy(ts_pool_);
    if (copy_cl_) zeCommandListDestroy(copy_cl_);
    for (auto ev : copy_events_) zeEventDestroy(ev);
    if (copy_pool_) zeEventPoolDestroy(copy_pool_);
    for (auto rc : recorded_cls_) zeCommandListDestroy(rc);
    if (queue_) zeCommandQueueDestroy(queue_);
    if (cmdlist_) zeCommandListDestroy(cmdlist_);
    for (auto& kv : kernels_) zeKernelDestroy(kv.second);
    for (auto m : modules_) zeModuleDestroy(m);
    {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        for (auto& r : vmem_ranges_) {
            if (r.va_base && vmem_chunk_bytes_ > 0) {
                for (size_t c = 0; c < r.mapped_chunks; ++c) {
                    zeVirtualMemUnmap(context_, static_cast<uint8_t*>(r.va_base) + c * vmem_chunk_bytes_, vmem_chunk_bytes_);
                }
                zeVirtualMemFree(context_, r.va_base, r.reserved_bytes);
            }
            for (auto pm : r.fixed_phys) if (pm) zePhysicalMemDestroy(context_, pm);
        }
        vmem_ranges_.clear();
        for (auto pm : vmem_phys_) {
            if (pm) zePhysicalMemDestroy(context_, pm);
        }
        vmem_phys_.clear();
        vmem_free_chunks_.clear();
        vmem_ready_ = false;
        vmem_max_chunks_ = 0;
        vmem_chunk_bytes_ = 0;
    }
    for (auto p : device_allocs_) zeMemFree(context_, p);
    for (auto p : host_allocs_) zeMemFree(context_, p);
    for (const auto& ip : imported_host_allocs_) {
        if (zex_release_ext_ptr_ && driver_) {
            ze_result_t r = zex_release_ext_ptr_(driver_, ip.first);
            if (r != ZE_RESULT_SUCCESS) {
                std::fprintf(stderr, "[L0] warning: zexDriverReleaseImportedPointer failed (0x%x)\n", (unsigned)r);
                continue;
            }
        }
        xep::aligned_free(ip.first);
    }
    imported_host_allocs_.clear();
    if (owns_context_ && context_) zeContextDestroy(context_);
}

ze_module_handle_t L0Runtime::load_zebin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open zebin: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> bin(sz);
    ifs.read(reinterpret_cast<char*>(bin.data()), (std::streamsize)sz);

    ze_module_desc_t mdesc{}; mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_NATIVE;
    mdesc.inputSize = bin.size();
    mdesc.pInputModule = bin.data();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = "zeModuleCreate failed for " + path;
        if (log) {
            size_t lsz = 0;
            zeModuleBuildLogGetString(log, &lsz, nullptr);
            if (lsz > 0) {
                std::string s(lsz, '\0');
                zeModuleBuildLogGetString(log, &lsz, s.data());
                msg += ": " + s;
            }
            zeModuleBuildLogDestroy(log);
        }
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}


ze_module_handle_t L0Runtime::load_spirv(const std::string& path, const std::string& build_flags) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V module: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> spv(sz);
    ifs.read(reinterpret_cast<char*>(spv.data()), (std::streamsize)sz);

    ze_module_desc_t mdesc{};
    mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
    mdesc.inputSize = spv.size();
    mdesc.pInputModule = spv.data();
    mdesc.pBuildFlags = build_flags.empty() ? nullptr : build_flags.c_str();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = "zeModuleCreate(SPIR-V) failed for " + path;
        if (log) {
            size_t lsz = 0;
            zeModuleBuildLogGetString(log, &lsz, nullptr);
            if (lsz > 0) {
                std::string ls(lsz, '\0');
                zeModuleBuildLogGetString(log, &lsz, ls.data());
                msg += ": " + ls;
            }
            zeModuleBuildLogDestroy(log);
        }
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}

ze_module_handle_t L0Runtime::load_module(const std::string& kernel_dir, const std::string& stem,
                                          const std::string& jit_build_flags) {
    if (!force_spirv_ && !arch_tag_.empty()) {
        std::string aot = kernel_dir + "/" + stem + "_" + arch_tag_ + ".bin";
        std::ifstream test(aot, std::ios::binary);
        if (test.good()) {
            try {
                return load_zebin(aot);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[L0] AOT load failed for %s (%s); falling back to SPIR-V JIT\n",
                             aot.c_str(), e.what());
            }
        }
    }
    std::string spv = kernel_dir + "/" + stem + ".spv";
    {
        std::ifstream test(spv, std::ios::binary);
        if (test.good()) {
            if (!spirv_notified_) {
                std::printf("[L0] Notice: using portable SPIR-V JIT (%s); first compile takes a few seconds.\n",
                            force_spirv_ ? "--force-spirv requested" : "no prebuilt AOT for this GPU arch");
                spirv_notified_ = true;
            }
            return load_spirv(spv, jit_build_flags);
        }
    }
    throw std::runtime_error("No compatible AOT (.bin) or SPIR-V (.spv) kernel module found for " + stem + " in " + kernel_dir);
}

void L0Runtime::check_vram_budget(size_t extra_bytes, const char* what) const {
    if (total_vram_bytes_ == 0) return;
    const uint64_t kMargin = vram_reserve_bytes();
    uint64_t projected = alloc_device_bytes_ + extra_bytes;
    if (projected + kMargin > total_vram_bytes_) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
                      "VRAM budget exceeded for %s: need %.2f GiB (+%.2f GiB driver reserve) > %.2f GiB %s on %s. "
                      "To make it fit, try in this order: "
                      "--moe-cache-slots auto (Qwen4 MoE / Gemma-4-26B-A4B: keep a GPU LRU cache of routed experts, stream the rest from pinned host RAM), "
                      "--no-vision (saves ~1.0 GiB), --no-mtp, --prefill-chunk 1024 (or 512: shrinks the prefill arena), "
                      "a smaller --max-seq, or --tp 2 on two cards. "
                      "To split the model across machines instead, see docs/CASCADIA.md.",
                      what, projected / 1073741824.0, kMargin / 1073741824.0, total_vram_bytes_ / 1073741824.0,
                      vram_capped_ ? "available under --vram-cap" : "of device memory", device_name_.c_str());
        throw std::runtime_error(buf);
    }
}

void L0Runtime::register_kernel_props(ze_kernel_handle_t k, const std::string& name, bool optional_kernel) {
    ze_kernel_properties_t zprops{};
    zprops.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_result_t zr = zeKernelGetProperties(k, &zprops);
    if (zr != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(k);
        ze_check(zr, ("zeKernelGetProperties(" + name + ")").c_str());
    }
    KernelMemoryProps props{zprops.spillMemSize, zprops.privateMemSize, zprops.maxSubgroupSize};
    kernel_mem_props_[k] = props;

    const KernelSpillCreateAction action = kernel_spill_create_action(props.spill_mem_size, optional_kernel,
                                                                      allow_kernel_spills_);
    if (props.spill_mem_size != 0) {
        const char* policy = allow_kernel_spills_ ? "allowed by XE_ALLOW_KERNEL_SPILLS=1"
                             : action == KernelSpillCreateAction::FailAtCreate ? "failing closed now"
                             : "optional probe; failing closed before first dispatch";
        std::fprintf(stderr,
                     "[L0] kernel %s: spillMemSize=%u privateMemSize=%u maxSubgroupSize=%u "
                     "(zero-spill contract violated; %s)\n",
                     name.c_str(), props.spill_mem_size, props.private_mem_size, props.max_subgroup_size, policy);
        if (action == KernelSpillCreateAction::FailAtCreate) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "zero-spill kernel contract violated for required kernel %s: spillMemSize=%u "
                          "privateMemSize=%u maxSubgroupSize=%u (set XE_ALLOW_KERNEL_SPILLS=1 only for diagnostics)",
                          name.c_str(), props.spill_mem_size, props.private_mem_size, props.max_subgroup_size);
            zeKernelDestroy(k);
            throw std::runtime_error(buf);
        }
        if (action == KernelSpillCreateAction::FailAtFirstDispatch) ++spilling_kernel_count_;
    } else if (env_flag_on("XE_L0_KERNEL_PROPS")) {
        std::printf("[L0] kernel %s: spillMemSize=0 privateMemSize=%u maxSubgroupSize=%u\n",
                    name.c_str(), props.private_mem_size, props.max_subgroup_size);
    }
}

void L0Runtime::validate_kernel_dispatch(ze_kernel_handle_t k) const {
    if (allow_kernel_spills_ || spilling_kernel_count_ == 0) return;
    const auto it = kernel_mem_props_.find(k);
    if (it == kernel_mem_props_.end() || !kernel_spill_blocks_dispatch(it->second.spill_mem_size, false)) return;
    const auto ni = kernel_names_.find(k);
    const std::string name = ni != kernel_names_.end() ? ni->second : "unknown";
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "zero-spill kernel contract violated before dispatching optional kernel %s: spillMemSize=%u "
                  "privateMemSize=%u maxSubgroupSize=%u (set XE_ALLOW_KERNEL_SPILLS=1 only for diagnostics)",
                  name.c_str(), it->second.spill_mem_size, it->second.private_mem_size, it->second.max_subgroup_size);
    throw std::runtime_error(buf);
}

ze_kernel_handle_t L0Runtime::get_kernel(ze_module_handle_t mod, const std::string& name) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(mod)) + ":" + name;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) {
        const auto pi = kernel_mem_props_.find(it->second);
        if (!allow_kernel_spills_ && pi != kernel_mem_props_.end() && pi->second.spill_mem_size != 0) {
            throw std::runtime_error("zero-spill kernel contract violated for required kernel " + name +
                                     " (kernel was first obtained through an optional probe)");
        }
        return it->second;
    }
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r != ZE_RESULT_SUCCESS) {
        throw std::runtime_error("zeKernelCreate failed for " + name);
    }
    register_kernel_props(k, name, false);
    kernels_[key] = k;
    kernel_names_[k] = name;
    return k;
}

ze_kernel_handle_t L0Runtime::try_get_kernel(ze_module_handle_t mod, const std::string& name) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(mod)) + ":" + name;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) return it->second;
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r == ZE_RESULT_ERROR_INVALID_KERNEL_NAME) return nullptr;
    if (r != ZE_RESULT_SUCCESS) ze_check(r, ("zeKernelCreate(" + name + ")").c_str());
    register_kernel_props(k, name, true);
    kernels_[key] = k;
    kernel_names_[k] = name;
    return k;
}

void* L0Runtime::alloc_device(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ == UncompressedPolicy::All);
}

void* L0Runtime::alloc_device_peer(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ != UncompressedPolicy::None);
}

void* L0Runtime::alloc_device_impl(size_t bytes, size_t align, bool uncompressed) {
    if (bytes == 0) bytes = 64;
    check_vram_budget(bytes, vram_capped_ ? "simulated --vram-cap" : "device allocation");
    if (max_alloc_bytes_ > 0 && bytes > max_alloc_bytes_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Single GPU allocation %.2f GiB exceeds device maxMemAllocSize (%.2f GiB) on %s. Reduce --max-seq.",
                      bytes / 1073741824.0, max_alloc_bytes_ / 1073741824.0, device_name_.c_str());
        throw std::runtime_error(buf);
    }
    ze_memory_compression_hints_ext_desc_t hint{};
    hint.stype = ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
    hint.flags = ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;
    ze_device_mem_alloc_desc_t ddesc{}; ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ddesc.pNext = (uncompressed && has_compression_hints_ext_) ? &hint : nullptr;
    ddesc.flags = 0;
    ddesc.ordinal = 0;
    void* ptr = nullptr;
    ze_check(zeMemAllocDevice(context_, &ddesc, bytes, align, device_, &ptr), "zeMemAllocDevice");
    device_allocs_.push_back(ptr);
    alloc_device_bytes_ += bytes;
    return ptr;
}

void L0Runtime::free_device(void* ptr, size_t bytes) {
    if (ptr == nullptr) return;
    if (bytes == 0) bytes = 64;
    auto it = std::find(device_allocs_.begin(), device_allocs_.end(), ptr);
    if (it == device_allocs_.end()) throw std::runtime_error("free_device: pointer was not allocated by alloc_device*");
    sync(); // nothing queued may still read the allocation
    ze_check(zeMemFree(context_, ptr), "zeMemFree");
    device_allocs_.erase(it);
    alloc_device_bytes_ = alloc_device_bytes_ >= bytes ? alloc_device_bytes_ - bytes : 0;
}

void* L0Runtime::alloc_host(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 64;
    ze_host_mem_alloc_desc_t hdesc{}; hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_check(zeMemAllocHost(context_, &hdesc, bytes, align, &ptr), "zeMemAllocHost");
    host_allocs_.push_back(ptr);
    return ptr;
}

void* L0Runtime::alloc_host_cached(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 64;
    ze_host_mem_alloc_desc_t hdesc{}; hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    hdesc.flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED;
    void* ptr = nullptr;
    if (zeMemAllocHost(context_, &hdesc, bytes, align, &ptr) != ZE_RESULT_SUCCESS) {
        hdesc.flags = 0;
        ze_check(zeMemAllocHost(context_, &hdesc, bytes, align, &ptr), "zeMemAllocHost");
    }
    host_allocs_.push_back(ptr);
    return ptr;
}

void* L0Runtime::alloc_host_wc(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 64;
    ze_host_mem_alloc_desc_t hdesc{}; hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    hdesc.flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED;
    void* ptr = nullptr;
    if (zeMemAllocHost(context_, &hdesc, bytes, align, &ptr) != ZE_RESULT_SUCCESS) {
        hdesc.flags = 0;
        ze_check(zeMemAllocHost(context_, &hdesc, bytes, align, &ptr), "zeMemAllocHost");
    }
    host_allocs_.push_back(ptr);
    return ptr;
}

void L0Runtime::free_host(void* ptr) {
    if (ptr == nullptr) return;
    auto it = std::find(host_allocs_.begin(), host_allocs_.end(), ptr);
    if (it == host_allocs_.end()) throw std::runtime_error("free_host: pointer was not allocated by alloc_host");
    sync();
    if (copy_cl_) sync_bcs();
    ze_check(zeMemFree(context_, ptr), "zeMemFree(host)");
    host_allocs_.erase(it);
}

void* L0Runtime::alloc_imported_host(size_t bytes) {
    if (!zex_import_probed_) {
        zex_import_probed_ = true;
        ZexImportExtPtrFn imp = nullptr;
        ZexReleaseExtPtrFn rel = nullptr;
        const ze_result_t ri = zeDriverGetExtensionFunctionAddress(driver_, "zexDriverImportExternalPointer", reinterpret_cast<void**>(&imp));
        const ze_result_t rr = zeDriverGetExtensionFunctionAddress(driver_, "zexDriverReleaseImportedPointer", reinterpret_cast<void**>(&rel));
        if (ri == ZE_RESULT_SUCCESS && rr == ZE_RESULT_SUCCESS && imp != nullptr && rel != nullptr) {
            zex_import_ext_ptr_ = imp;
            zex_release_ext_ptr_ = rel;
        }
    }
    if (!zex_import_ext_ptr_ || !zex_release_ext_ptr_) return nullptr;

    const size_t alloc_bytes = ((bytes == 0 ? 4096u : bytes) + 4095u) & ~size_t(4095u);
    imported_host_allocs_.reserve(imported_host_allocs_.size() + 1);
    void* ptr = nullptr;
    if (xep::aligned_alloc_ptr(&ptr, 4096, alloc_bytes) != 0 || ptr == nullptr) return nullptr;
    uint8_t* p = static_cast<uint8_t*>(ptr);
    for (size_t off = 0; off < alloc_bytes; off += 4096) p[off] = 0;
    const ze_result_t r = zex_import_ext_ptr_(driver_, ptr, alloc_bytes);
    if (r != ZE_RESULT_SUCCESS) {
        xep::aligned_free(ptr);
        return nullptr;
    }
    try { imported_host_allocs_.push_back({ptr, alloc_bytes}); } catch (...) {
        if (zex_release_ext_ptr_(driver_, ptr) == ZE_RESULT_SUCCESS) xep::aligned_free(ptr);
        throw;
    }
    return ptr;
}

void L0Runtime::free_imported_host(void* ptr, size_t bytes) {
    (void)bytes;
    if (ptr == nullptr) return;
    auto it = std::find_if(imported_host_allocs_.begin(), imported_host_allocs_.end(),
                           [ptr](const auto& ip) { return ip.first == ptr; });
    if (it == imported_host_allocs_.end()) throw std::runtime_error("free_imported_host: pointer was not allocated by alloc_imported_host");
    sync();
    if (copy_cl_) sync_bcs();
    if (queue_) sync_queue();
    ze_check(zex_release_ext_ptr_(driver_, ptr), "zexDriverReleaseImportedPointer");
    imported_host_allocs_.erase(it);
    xep::aligned_free(ptr);
}

bool L0Runtime::init_copy_engine(uint32_t n_events, bool all_devices) {
    if (n_events == 0) throw std::runtime_error("init_copy_engine needs at least one event");
    if (copy_cl_ != nullptr) {
        if (all_devices && !copy_pool_all_devices_) return false;
        return n_events <= copy_events_.size();
    }
    if (copy_probed_) return false;
    copy_probed_ = true;
    uint32_t qg_cnt = 0;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, nullptr) != ZE_RESULT_SUCCESS || qg_cnt == 0) return false;
    std::vector<ze_command_queue_group_properties_t> qgp(qg_cnt);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, qgp.data()) != ZE_RESULT_SUCCESS) return false;
    int copy_ord = -1;
    for (uint32_t i = 0; i < qg_cnt; ++i) {
        const auto f = qgp[i].flags;
        if ((f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) { copy_ord = (int)i; break; }
    }
    if (copy_ord < 0) return false;
    ze_command_queue_desc_t qd{}; qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = (uint32_t)copy_ord; qd.index = 0;
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreateImmediate(context_, device_, &qd, &cl) != ZE_RESULT_SUCCESS) return false;
    ze_event_pool_desc_t pd{}; pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE; pd.count = n_events;
    ze_event_pool_handle_t pool = nullptr;
    const uint32_t n_pool_devices = all_devices ? 0u : 1u;
    ze_device_handle_t* pool_devices = all_devices ? nullptr : &device_;
    if (zeEventPoolCreate(context_, &pd, n_pool_devices, pool_devices, &pool) != ZE_RESULT_SUCCESS) { zeCommandListDestroy(cl); return false; }
    std::vector<ze_event_handle_t> evs;
    for (uint32_t i = 0; i < n_events; ++i) {
        ze_event_desc_t ed{}; ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.index = i; ed.signal = ed.wait = all_devices ? (ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE) : ZE_EVENT_SCOPE_FLAG_HOST;
        ze_event_handle_t ev = nullptr;
        if (zeEventCreate(pool, &ed, &ev) != ZE_RESULT_SUCCESS) {
            for (auto e : evs) zeEventDestroy(e);
            zeEventPoolDestroy(pool); zeCommandListDestroy(cl);
            return false;
        }
        evs.push_back(ev);
    }
    copy_cl_ = cl; copy_pool_ = pool; copy_events_ = std::move(evs); copy_pool_all_devices_ = all_devices;
    return true;
}

void L0Runtime::event_host_reset(ze_event_handle_t ev) {
    ze_check(zeEventHostReset(ev), "zeEventHostReset");
}

void L0Runtime::event_host_sync(ze_event_handle_t ev) {
    const HostScope prof(HostPhase::Sync);
    ze_check(zeEventHostSynchronize(ev, UINT64_MAX), "zeEventHostSynchronize");
}

void L0Runtime::copy_bcs(void* dst, const void* src, size_t bytes, ze_event_handle_t signal,
                         uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) throw std::runtime_error("copy_bcs of zero bytes cannot signal its event");
    if (!copy_cl_) throw std::runtime_error("copy_bcs without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst, src, bytes, signal, wait_count, waits), "copy_bcs");
}

void L0Runtime::h2d_bcs(void* dst_dev, const void* src_host, size_t bytes, ze_event_handle_t signal_or_null) {
    if (bytes == 0) throw std::runtime_error("h2d_bcs of zero bytes cannot signal its event");
    if (!copy_cl_) throw std::runtime_error("h2d_bcs without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst_dev, src_host, bytes, signal_or_null, 0, nullptr), "h2d_bcs");
}

void L0Runtime::d2h_bcs(void* dst_host, const void* src_dev, size_t bytes, ze_event_handle_t signal_or_null) {
    if (bytes == 0) return;
    if (!copy_cl_) throw std::runtime_error("d2h_bcs without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst_host, src_dev, bytes, signal_or_null, 0, nullptr), "d2h_bcs");
}

bool L0Runtime::create_host_event_pair(ze_event_pool_handle_t& pool, ze_event_handle_t& ev0, ze_event_handle_t& ev1) {
    pool = nullptr; ev0 = nullptr; ev1 = nullptr;
    ze_event_pool_desc_t epd{}; epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    epd.count = 2;
    if (zeEventPoolCreate(context_, &epd, 1, &device_, &pool) != ZE_RESULT_SUCCESS) return false;
    ze_event_desc_t ed{}; ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.wait   = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
    ed.index = 0;
    if (zeEventCreate(pool, &ed, &ev0) != ZE_RESULT_SUCCESS) { zeEventPoolDestroy(pool); pool = nullptr; return false; }
    ed.index = 1;
    if (zeEventCreate(pool, &ed, &ev1) != ZE_RESULT_SUCCESS) { zeEventDestroy(ev0); zeEventPoolDestroy(pool); pool = nullptr; ev0 = nullptr; return false; }
    return true;
}

void L0Runtime::bcs_wait(ze_event_handle_t ev) {
    if (!copy_cl_) throw std::runtime_error("bcs_wait without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendWaitOnEvents(copy_cl_, 1, &ev), "bcs_wait");
}

void L0Runtime::ccs_wait(ze_event_handle_t ev) {
    drain_before_imm_append();
    ze_check(zeCommandListAppendWaitOnEvents(active_cl_, 1, &ev), "ccs_wait");
}

void L0Runtime::ccs_barrier_signal(ze_event_handle_t ev) {
    drain_before_imm_append();
    ze_check(zeCommandListAppendBarrier(active_cl_, ev, 0, nullptr), "ccs_barrier_signal");
}

void L0Runtime::sync_bcs() {
    const HostScope prof(HostPhase::Sync);
    if (copy_cl_) ze_check(zeCommandListHostSynchronize(copy_cl_, UINT64_MAX), "sync_bcs");
}

void L0Runtime::h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_host, bytes, nullptr, 0, nullptr), "h2d");
}

void L0Runtime::d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_host, src_dev, bytes, nullptr, 0, nullptr), "d2h");
}

void L0Runtime::d2d(void* dst_dev, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_dev, bytes, nullptr, 0, nullptr), "d2d");
}

void L0Runtime::memset_zero(void* dst_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    uint8_t zero = 0;
    ze_check(zeCommandListAppendMemoryFill(active_cl_, dst_dev, &zero, 1, bytes, nullptr, 0, nullptr), "memset_zero");
}

void L0Runtime::barrier() {
    drain_before_imm_append();
    ze_check(zeCommandListAppendBarrier(active_cl_, nullptr, 0, nullptr), "barrier");
}

template <class Wait> ze_result_t L0Runtime::host_wait(Wait&& wait) {
    if (!spin_sync_) return wait(UINT64_MAX);
    using std::chrono::microseconds;
    return spin_then_block(ZE_RESULT_NOT_READY, microseconds(200), microseconds(20000),
                           [&] { return wait(0); }, [&] { return wait(UINT64_MAX); });
}

void L0Runtime::sync() {
    const HostScope prof(HostPhase::Sync);
    ze_check(host_wait([this](uint64_t ns) { return zeCommandListHostSynchronize(cmdlist_, ns); }), "sync");
}

ze_command_list_handle_t L0Runtime::begin_record() {
    record_phase_.emplace(HostPhase::Record);
    ze_command_list_desc_t desc{}; desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = compute_ord_;
    desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(context_, device_, &desc, &cl), "zeCommandListCreate(record)");
    ++records_;
    recorded_cls_.push_back(cl);
    active_cl_ = cl;
    return cl;
}


void L0Runtime::end_record(ze_command_list_handle_t cl) {
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    active_cl_ = cmdlist_;
    record_phase_.reset();
}

void L0Runtime::submit_recorded(ze_command_list_handle_t cl) {
    const HostScope prof(HostPhase::Submit);
    ze_check(zeCommandQueueExecuteCommandLists(queue_, 1, &cl, nullptr), "zeCommandQueueExecuteCommandLists");
    ++submit_seq_;
}

void L0Runtime::sync_queue() {
    const HostScope prof(HostPhase::Sync);
    const uint64_t seq = submit_seq_;
    ze_check(host_wait([this](uint64_t ns) { return zeCommandQueueSynchronize(queue_, ns); }), "zeCommandQueueSynchronize");
    synced_seq_ = seq;
}

void L0Runtime::destroy_recorded(ze_command_list_handle_t cl) {
    if (!cl) return;
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(recorded)");
    for (auto it = recorded_cls_.begin(); it != recorded_cls_.end(); ++it) {
        if (*it == cl) { recorded_cls_.erase(it); break; }
    }
}

void L0Runtime::execute_recorded(ze_command_list_handle_t cl) {
    submit_recorded(cl);
    sync_queue();
}


void L0Runtime::ts_init(size_t max_events) {
    if (ts_pool_) return;
    ze_event_pool_desc_t pdesc{};
    pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pdesc.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pdesc.count = (uint32_t)max_events;
    ze_check(zeEventPoolCreate(context_, &pdesc, 1, &device_, &ts_pool_), "zeEventPoolCreate(ts)");
    ts_events_.resize(max_events, nullptr);
    for (size_t i = 0; i < max_events; ++i) {
        ze_event_desc_t edesc{};
        edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        edesc.index = (uint32_t)i;
        edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        edesc.wait = 0;
        ze_check(zeEventCreate(ts_pool_, &edesc, &ts_events_[i]), "zeEventCreate(ts)");
    }
    ts_enabled_ = true;
}

void L0Runtime::ts_begin() {
    if (!ts_enabled_) return;
    for (size_t i = 0; i < ts_cursor_; ++i) {
        zeEventHostReset(ts_events_[i]);
    }
    ts_cursor_ = 0;
    ts_launch_names_.clear();
    ts_recording_ = true;
}

void L0Runtime::ts_dump(const char* tag, double wall_ms) {
    if (!ts_enabled_ || !ts_recording_) return;
    ts_recording_ = false;
    struct Stat { int count = 0; double ms = 0.0; };
    std::unordered_map<std::string, Stat> agg;
    double total_gpu_ms = 0.0;
    uint64_t min_start = UINT64_MAX, max_end = 0;
    for (size_t i = 0; i < ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(ts_events_[i], &tr) == ZE_RESULT_SUCCESS) {
            uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & ts_mask_;
            double ms = static_cast<double>(dt) * ts_ns_per_tick_ * 1e-6;
            auto& st = agg[ts_launch_names_[i]];
            st.count += 1;
            st.ms += ms;
            total_gpu_ms += ms;
            if (tr.global.kernelStart < min_start) min_start = tr.global.kernelStart;
            if (tr.global.kernelEnd > max_end) max_end = tr.global.kernelEnd;
        }
    }
    double span_ms = (max_end > min_start) ? static_cast<double>((max_end - min_start) & ts_mask_) * ts_ns_per_tick_ * 1e-6 : 0.0;
    std::vector<std::pair<std::string, Stat>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::fprintf(stderr, "\n[TS-PROFILE %s] launches=%zu | gpu_active=%.3fms | gpu_span=%.3fms | gaps=%.3fms | host_wall=%.3fms\n",
                 tag, ts_cursor_, total_gpu_ms, span_ms, span_ms - total_gpu_ms, wall_ms);
    for (const auto& kv : rows) {
        std::fprintf(stderr, "  %-42s x%4d  %8.3f ms  (%5.1f%%)  avg=%6.1f us\n",
                     kv.first.c_str(), kv.second.count, kv.second.ms,
                     total_gpu_ms > 0 ? 100.0 * kv.second.ms / total_gpu_ms : 0.0,
                     kv.second.count > 0 ? kv.second.ms * 1000.0 / kv.second.count : 0.0);
    }
}

bool L0Runtime::vmem_init(size_t pool_bytes) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (vmem_ready_) {
        size_t new_max = pool_bytes / vmem_chunk_bytes_;
        if (new_max > vmem_max_chunks_) vmem_max_chunks_ = new_max;
        return true;
    }
    constexpr size_t kTargetChunk = 2ULL << 20; // 2 MiB: matches Xe2 2 MiB PPGTT pages & keeps handle count small
    size_t ps = 0;
    if (zeVirtualMemQueryPageSize(context_, device_, kTargetChunk, &ps) != ZE_RESULT_SUCCESS || ps == 0) {
        return false;
    }
    const size_t chunk = ((kTargetChunk + ps - 1) / ps) * ps;
    if (pool_bytes < chunk) return false;

    // One-chunk smoke check so drivers without working virtual-memory mapping fall back cleanly.
    void* test_va = nullptr;
    if (zeVirtualMemReserve(context_, nullptr, chunk, &test_va) != ZE_RESULT_SUCCESS || !test_va) {
        return false;
    }
    ze_physical_mem_desc_t pd{};
    pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    pd.size = chunk;
    ze_physical_mem_handle_t test_pm = nullptr;
    if (zePhysicalMemCreate(context_, device_, &pd, &test_pm) != ZE_RESULT_SUCCESS || !test_pm) {
        zeVirtualMemFree(context_, test_va, chunk);
        return false;
    }
    ze_result_t mr = zeVirtualMemMap(context_, test_va, chunk, test_pm, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (mr == ZE_RESULT_SUCCESS) {
        zeVirtualMemUnmap(context_, test_va, chunk);
    }
    zeVirtualMemFree(context_, test_va, chunk);
    zePhysicalMemDestroy(context_, test_pm);
    if (mr != ZE_RESULT_SUCCESS) return false;

    vmem_chunk_bytes_ = chunk;
    vmem_max_chunks_ = pool_bytes / chunk;
    vmem_ready_ = true;
    return true;
}

int L0Runtime::vmem_reserve(size_t bytes, void** out_va) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_chunk_bytes_ == 0) {
        throw std::runtime_error("vmem_reserve called before vmem_init");
    }
    const size_t aligned = ((std::max<size_t>(bytes, 1) + vmem_chunk_bytes_ - 1) / vmem_chunk_bytes_) * vmem_chunk_bytes_;
    void* va = nullptr;
    ze_check(zeVirtualMemReserve(context_, nullptr, aligned, &va), "zeVirtualMemReserve");
    VmemRange r;
    r.va_base = va;
    r.reserved_bytes = aligned;
    r.mapped_chunks = 0;
    r.chunk_ids.assign(aligned / vmem_chunk_bytes_, -1);
    const int id = static_cast<int>(vmem_ranges_.size());
    vmem_ranges_.push_back(std::move(r));
    if (out_va) *out_va = va;
    return id;
}

ze_result_t L0Runtime::vmem_trim_unlocked(VmemRange& r, size_t keep_chunks) {
    keep_chunks = std::max(keep_chunks, r.fixed_chunks);
    while (r.mapped_chunks > keep_chunks) {
        const size_t c = r.mapped_chunks - 1;
        const ze_result_t res =
            zeVirtualMemUnmap(context_, static_cast<uint8_t*>(r.va_base) + c * vmem_chunk_bytes_, vmem_chunk_bytes_);
        if (res != ZE_RESULT_SUCCESS) return res;
        if (r.chunk_ids[c] >= 0) vmem_free_chunks_.push_back(r.chunk_ids[c]);
        r.chunk_ids[c] = -1;
        --r.mapped_chunks;
    }
    return ZE_RESULT_SUCCESS;
}

bool L0Runtime::vmem_map_next_unlocked(VmemRange& r) {
    const size_t c = r.mapped_chunks;
    int phys_id = -1;
    if (!vmem_free_chunks_.empty()) {
        phys_id = vmem_free_chunks_.back();
        vmem_free_chunks_.pop_back();
    } else {
        if (vmem_phys_.size() >= vmem_max_chunks_) return false;
        ze_physical_mem_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
        pd.size = vmem_chunk_bytes_;
        ze_physical_mem_handle_t pm = nullptr;
        if (zePhysicalMemCreate(context_, device_, &pd, &pm) != ZE_RESULT_SUCCESS || !pm) return false;
        phys_id = static_cast<int>(vmem_phys_.size());
        vmem_phys_.push_back(pm);
        alloc_device_bytes_ += vmem_chunk_bytes_;
    }
    void* chunk_va = static_cast<uint8_t*>(r.va_base) + c * vmem_chunk_bytes_;
    if (zeVirtualMemMap(context_, chunk_va, vmem_chunk_bytes_, vmem_phys_[static_cast<size_t>(phys_id)], 0,
                        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE) != ZE_RESULT_SUCCESS) {
        vmem_free_chunks_.push_back(phys_id);
        return false;
    }
    r.chunk_ids[c] = phys_id;
    r.mapped_chunks = c + 1;
    return true;
}

bool L0Runtime::vmem_ensure_mapped_all(std::span<const VmemGrow> grows) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_) return false;
    size_t need = 0;
    for (const VmemGrow& g : grows) {
        if (g.range_id < 0 || static_cast<size_t>(g.range_id) >= vmem_ranges_.size()) return false;
        if (g.byte_end == 0) continue;
        const auto& r = vmem_ranges_[static_cast<size_t>(g.range_id)];
        const size_t want = (g.byte_end + vmem_chunk_bytes_ - 1) / vmem_chunk_bytes_;
        if (want > r.chunk_ids.size()) {
            throw std::runtime_error("vmem_ensure_mapped: byte_end exceeds reserved virtual range");
        }
        if (want > r.mapped_chunks) need += want - r.mapped_chunks;
    }
    if (need > vmem_available_chunks_unlocked()) return false;

    // Range id and page count before this call, in first-touch order, so a refusal can undo exactly what
    // this call mapped.
    std::vector<std::pair<int, size_t>> before;
    before.reserve(grows.size());
    for (const VmemGrow& g : grows) {
        if (g.byte_end == 0) continue;
        auto& r = vmem_ranges_[static_cast<size_t>(g.range_id)];
        const size_t want = (g.byte_end + vmem_chunk_bytes_ - 1) / vmem_chunk_bytes_;
        if (want <= r.mapped_chunks) continue;
        before.emplace_back(g.range_id, r.mapped_chunks);
        while (r.mapped_chunks < want) {
            if (vmem_map_next_unlocked(r)) continue;
            for (auto it = before.rbegin(); it != before.rend(); ++it) {
                (void)vmem_trim_unlocked(vmem_ranges_[static_cast<size_t>(it->first)], it->second);
            }
            return false;
        }
    }
    return true;
}

size_t L0Runtime::vmem_unmap_all(int range_id) {
    return vmem_trim(range_id, 0);
}

size_t L0Runtime::vmem_trim(int range_id, size_t keep_chunks) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || range_id < 0 || static_cast<size_t>(range_id) >= vmem_ranges_.size()) return 0;
    auto& r = vmem_ranges_[static_cast<size_t>(range_id)];
    const size_t before = r.mapped_chunks;
    ze_check(vmem_trim_unlocked(r, keep_chunks), "zeVirtualMemUnmap");
    return before - r.mapped_chunks;
}

int L0Runtime::vmem_reserve_elastic(size_t reserved_bytes, size_t fixed_bytes, void** out_va) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_chunk_bytes_ == 0) throw std::runtime_error("vmem_reserve_elastic called before vmem_init");
    const size_t chunk = vmem_chunk_bytes_;
    const size_t aligned = ((std::max<size_t>(reserved_bytes, 1) + chunk - 1) / chunk) * chunk;
    const size_t fixed = (fixed_bytes + chunk - 1) / chunk;
    if (fixed * chunk > aligned) throw std::invalid_argument("vmem_reserve_elastic: fixed part exceeds the reservation");
    check_vram_budget(fixed * chunk, vram_capped_ ? "simulated --vram-cap" : "device allocation");
    void* va = nullptr;
    ze_check(zeVirtualMemReserve(context_, nullptr, aligned, &va), "zeVirtualMemReserve");
    VmemRange r;
    r.va_base = va;
    r.reserved_bytes = aligned;
    r.chunk_ids.assign(aligned / chunk, -1);
    auto undo = [&]() {
        for (size_t c = 0; c < r.mapped_chunks; ++c) zeVirtualMemUnmap(context_, static_cast<uint8_t*>(va) + c * chunk, chunk);
        for (auto pm : r.fixed_phys) zePhysicalMemDestroy(context_, pm);
        zeVirtualMemFree(context_, va, aligned);
    };
    for (size_t c = 0; c < fixed; ++c) {
        ze_physical_mem_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
        pd.size = chunk;
        ze_physical_mem_handle_t pm = nullptr;
        ze_result_t res = zePhysicalMemCreate(context_, device_, &pd, &pm);
        if (res == ZE_RESULT_SUCCESS && pm == nullptr) res = ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
        if (res == ZE_RESULT_SUCCESS) {
            r.fixed_phys.push_back(pm);
            res = zeVirtualMemMap(context_, static_cast<uint8_t*>(va) + c * chunk, chunk, pm, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
        }
        if (res != ZE_RESULT_SUCCESS) {
            undo();
            ze_check(res, "vmem_reserve_elastic: fixed page");
        }
        r.mapped_chunks = c + 1;
    }
    r.fixed_chunks = fixed;
    alloc_device_bytes_ += fixed * chunk;
    const int id = static_cast<int>(vmem_ranges_.size());
    try {
        vmem_ranges_.push_back(std::move(r));
    } catch (...) {
        undo();
        alloc_device_bytes_ -= fixed * chunk;
        throw;
    }
    if (out_va) *out_va = va;
    return id;
}

} // namespace xe2
