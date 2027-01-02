// engine/src/bridge/idle_bridge.cpp - dlopen wrapper around pm_api.h.
// See idle_bridge.hpp. No GPU work, no logging of the args string.
#include "strata/bridge/idle_bridge.hpp"

#include <dlfcn.h>
#include <cstring>

namespace strata::bridge {
namespace {

template <typename Fn>
Fn resolve(void* handle, const char* name, std::string* err) {
    dlerror();
    void* sym = dlsym(handle, name);
    const char* e = dlerror();
    if (!sym || e) {
        if (err) *err = std::string("idle miner: symbol '") + name + "' not found";
        return nullptr;
    }
    return reinterpret_cast<Fn>(sym);
}

} // namespace

IdleBridge::~IdleBridge() {
    // Deliberately do NOT dlclose(): the miner's worker thread is
    // detached and may still be parked inside the library (e.g. in
    // pm_wait_resume or an OpenCL call) after the last pause.
    // Unmapping the .so under a live thread segfaults at exit.
    // The OS reclaims the mapping when the process ends.
    handle_ = nullptr;
    pm_start_ex_fn_ = nullptr;
    pm_pause_fn_ = nullptr;
}

IdleResult IdleBridge::load(const std::string& lib_path, std::string* err) {
    if (handle_) {
        // Already loaded: the library stays resident for the process
        // lifetime (see ~IdleBridge). A restart of mining is a
        // pm_start_ex call, not a second dlopen.
        if (err) err->clear();
        return IdleResult::Ok;
    }
    dlerror();
    void* h = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* de = dlerror();
        last_error_ = std::string("idle miner: dlopen failed: ") + (de ? de : "?");
        if (err) *err = last_error_;
        return IdleResult::LoadError;
    }
    handle_ = h;
    pm_start_ex_fn_ = resolve<decltype(pm_start_ex_fn_)>(h, "pm_start_ex", &last_error_);
    if (!pm_start_ex_fn_) {
        dlclose(h);
        handle_ = nullptr;
        if (err) *err = last_error_;
        return IdleResult::LoadError;
    }
    pm_pause_fn_ = resolve<decltype(pm_pause_fn_)>(h, "pm_pause", &last_error_);
    if (!pm_pause_fn_) {
        dlclose(h);
        handle_ = nullptr;
        if (err) *err = last_error_;
        return IdleResult::LoadError;
    }
    // Optional: handed-range start. Absence is not an error; start_with_ranges
    // falls back to pm_start_ex (the library simply ignores evicted blocks).
    pm_start_ranges_fn_ = resolve<decltype(pm_start_ranges_fn_)>(h, "pm_start_ranges", nullptr);
    last_error_.clear();
    return IdleResult::Ok;
}

IdleResult IdleBridge::start(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                             const std::string& args) {
    if (!handle_ || !pm_start_ex_fn_) return IdleResult::NotLoaded;
    // The args string is passed through verbatim and never logged.
    const int rc = pm_start_ex_fn_(big, small, small_bytes, args.empty() ? nullptr : args.c_str());
    if (rc == 0) return IdleResult::Ok;
    last_error_ = "idle miner: pm_start_ex refused (bad args, changed memory/args, or failed)";
    return IdleResult::Refused;
}

IdleResult IdleBridge::start_with_ranges(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                                         const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                         const std::string& args) {
    if (!pm_start_ranges_fn_) return start(big, small, small_bytes, args);
    std::vector<uint64_t> flat;
    flat.reserve(ranges.size() * 2);
    for (const auto& r : ranges) { flat.push_back(r.first); flat.push_back(r.second); }
    const int rc = pm_start_ranges_fn_(big, small, small_bytes, flat.empty() ? nullptr : flat.data(),
                                       flat.size(), args.empty() ? nullptr : args.c_str());
    if (rc == 0) return IdleResult::Ok;
    last_error_ = "idle miner: pm_start_ranges refused (bad args, changed memory/args, or failed)";
    return IdleResult::Refused;
}

IdleResult IdleBridge::pause(int timeout_ms) {
    if (!handle_ || !pm_pause_fn_) return IdleResult::NotLoaded;
    const int rc = pm_pause_fn_(timeout_ms);
    switch (rc) {
        case 0:  return IdleResult::Ok;
        case 1:  return IdleResult::DrainedFailed;
        default: return IdleResult::NotDrained;
    }
}

} // namespace strata::bridge
