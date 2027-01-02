// engine/src/bridge/idle_bridge.hpp - dlopen wrapper around the
// idle-miner C ABI (pm_api.h, ~/qhash/idle_miner_api_spec.md v1.0).
//
// The bridge owns no memory and no GPU state: the engine reserves
// the big/small ranges and hands them to pm_start_ex; the bridge
// only resolves symbols, forwards the args string, and maps the
// pause result. It is deliberately backend-agnostic: the library
// decides whether it is HIP, CUDA, or something else.
//
// Pause mapping (spec §2): 0 = drained, 1 = drained but the miner
// failed (fatal), -1 = NOT drained within the timeout. The caller
// must not run compute on -1.

#ifndef STRATA_BRIDGE_IDLE_BRIDGE_HPP
#define STRATA_BRIDGE_IDLE_BRIDGE_HPP

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::bridge {

// Result of an idle-miner operation.
enum class IdleResult {
    Ok,              // start accepted / pause drained
    Refused,         // pm_start_ex returned -1 (bad args, changed memory/args, library failed)
    DrainedFailed,   // pm_pause returned 1: drained, but the miner failed (fatal)
    NotDrained,      // pm_pause returned -1: still on the GPU; do not run compute
    NotLoaded,       // no library loaded
    LoadError,       // dlopen or symbol resolution failed
};

struct IdleMinerConfig {
    std::string lib_path;    // path to lib<coin>_idle.so
    std::string args;        // whitespace key=value string, passed through unlogged
};

class IdleBridge {
public:
    IdleBridge() = default;
    ~IdleBridge();

    IdleBridge(const IdleBridge&) = delete;
    IdleBridge& operator=(const IdleBridge&) = delete;

    // Load the library and resolve pm_start_ex / pm_pause (+ optional
    // pm_start). Returns IdleResult::Ok on success. No GPU work.
    IdleResult load(const std::string& lib_path, std::string* err = nullptr);

    // Start the miner over the engine-supplied ranges. `big` must
    // point at exactly 4 uint64_t device addresses; `small` is the
    // scratch pool base, `small_bytes` its size. Returns Ok when
    // pm_start_ex returned 0, Refused when it returned -1.
    IdleResult start(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                     const std::string& args);

    // As start(), plus handed ranges: flat (address, bytes) pairs for
    // engine-owned weight blocks the miner may carve from. Uses
    // pm_start_ranges when the library provides it, else falls back
    // to start() (ranges unused). The engine keeps the blocks
    // allocated either way.
    IdleResult start_with_ranges(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                                 const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                 const std::string& args);

    // Pause the miner. Returns Ok (0), DrainedFailed (1), or
    // NotDrained (-1). Caller must not run compute on NotDrained.
    IdleResult pause(int timeout_ms);

    // True once load() succeeded.
    bool loaded() const { return handle_ != nullptr; }

    // Last human-readable error (never contains the args string).
    const std::string& last_error() const { return last_error_; }

private:
    void* handle_ = nullptr;
    int (*pm_start_ex_fn_)(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                           const char* args) = nullptr;
    int (*pm_start_ranges_fn_)(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                               const uint64_t* ranges, size_t n_ranges, const char* args) = nullptr;
    int (*pm_pause_fn_)(int timeout_ms) = nullptr;
    std::string last_error_;
};

} // namespace strata::bridge

#endif // STRATA_BRIDGE_IDLE_BRIDGE_HPP
