// engine/src/glimmer/glimmer_engine.cu - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU CUDA engine

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "glimmer_hip_compat.hpp"
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
#include <rocblas/rocblas.h>
#include "glimmer_rocblas_tuning.hpp"
#endif
#include "glimmer_hip_flash_attn.cuh"
#include "glimmer_hip_kernels.cuh"
#include "glimmer_hip_quant.cuh"
#include "glimmer_hip_wmma.cuh"
#include "nc_elastic_hip.hpp"

#include "../glimmer_cpu_ffn.hpp"
#include "../glimmer_cpu_selector.hpp"
#include "../glimmer_engine.hpp"
#include "../glimmer_host_pool.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_planner.hpp"
#include "../glimmer_suffix.hpp"
#include "../glimmer_vision.hpp"
#include "../nc_image_ids.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ---- HIP Elastic VMM wrapper (uses hip/nc_elastic_hip.hpp with safe static fallback) ----

struct VmmBuffer {
    strata::nemochonk::NcVmmRange range;
    uintptr_t base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    int dev = 0;
    // Copy-growth mode: ROCm on Linux reports no VMM (hipDeviceAttributeVirtualMemoryManagementSupported
    // == 0), so the buffer is a plain allocation that grows by allocate + copy + free.  `base` MOVES on
    // growth: callers must re-read it after ensure_mapped() and drop anything that captured the old one.
    bool copy_mode = false;

    bool init_copy(int device, size_t total_bytes, size_t init_bytes) {
        release();
        dev = device;
        if (hipSetDevice(dev) != hipSuccess) return false;
        const size_t first = std::min(total_bytes, std::max<size_t>(init_bytes, 4096u));
        void* p = nullptr;
        if (hipMalloc(&p, first) != hipSuccess || !p) {
            (void)hipGetLastError();
            return false;
        }
        copy_mode = true;
        base = reinterpret_cast<uintptr_t>(p);
        reserved_bytes = total_bytes;
        mapped_bytes = first;
        gran = 1;
        return true;
    }

    bool init(int device, size_t total_bytes, size_t init_bytes) {
        release();
        dev = device;
        if (hipSetDevice(dev) != hipSuccess) return false;
        const uint64_t g = strata::nemochonk::nc_vmm_granularity(dev);
        if (g == 0) return false;
        gran = static_cast<size_t>(g);
        if (!range.reserve(dev, static_cast<uint64_t>(total_bytes))) return false;
        base = reinterpret_cast<uintptr_t>(range.base());
        reserved_bytes = static_cast<size_t>(range.chunks()) * gran;
        mapped_bytes = 0;
        if (init_bytes > 0 && !ensure_mapped(init_bytes)) {
            release();
            return false;
        }
        return true;
    }

    bool ensure_mapped(size_t need_bytes) {
        if (need_bytes <= mapped_bytes) return true;
        if (base == 0 || gran == 0) return false;
        if (copy_mode) {
            // The caller has synchronized every stream that reads or writes this buffer.
            const size_t want = std::min(need_bytes, reserved_bytes);
            if (want <= mapped_bytes) return true;
            if (hipSetDevice(dev) != hipSuccess) return false;
            void* p = nullptr;
            if (hipMalloc(&p, want) != hipSuccess || !p) {
                (void)hipGetLastError();
                return false;
            }
            if (hipMemcpy(p, reinterpret_cast<void*>(base), mapped_bytes, hipMemcpyDeviceToDevice) != hipSuccess) {
                (void)hipGetLastError();
                (void)hipFree(p);
                return false;
            }
            (void)hipFree(reinterpret_cast<void*>(base));
            base = reinterpret_cast<uintptr_t>(p);
            mapped_bytes = want;
            return true;
        }
        const size_t clamped = std::min(need_bytes, reserved_bytes);
        const int64_t want_chunks = static_cast<int64_t>((clamped + gran - 1) / gran);
        const int64_t cur_chunks = range.mapped_prefix();
        if (want_chunks <= cur_chunks) {
            mapped_bytes = static_cast<size_t>(cur_chunks) * gran;
            return true;
        }
        if (hipSetDevice(dev) != hipSuccess) return false;
        if (!range.map_range(cur_chunks, want_chunks, []() -> uint64_t { return 0; })) {
            return false;
        }
        mapped_bytes = static_cast<size_t>(range.mapped_bytes());
        return true;
    }

    // Copy mode only: give back everything past keep_bytes (allocate + copy + free; `base` MOVES).
    // The caller has synchronized every stream that reads or writes this buffer.
    bool shrink_copy(size_t keep_bytes) {
        if (!copy_mode || base == 0) return false;
        const size_t want = std::max<size_t>(keep_bytes, 4096u);
        if (want >= mapped_bytes) return true;
        if (hipSetDevice(dev) != hipSuccess) return false;
        void* p = nullptr;
        if (hipMalloc(&p, want) != hipSuccess || !p) {
            (void)hipGetLastError();
            return false;
        }
        if (hipMemcpy(p, reinterpret_cast<void*>(base), want, hipMemcpyDeviceToDevice) != hipSuccess) {
            (void)hipGetLastError();
            (void)hipFree(p);
            return false;
        }
        (void)hipFree(reinterpret_cast<void*>(base));
        base = reinterpret_cast<uintptr_t>(p);
        mapped_bytes = want;
        return true;
    }

    void release() {
        if (copy_mode) {
            if (base != 0) {
                (void)hipSetDevice(dev);
                (void)hipFree(reinterpret_cast<void*>(base));
            }
            copy_mode = false;
        } else {
            range.release();
        }
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
        gran = 0;
    }

    ~VmmBuffer() { release(); }
    VmmBuffer() = default;
    VmmBuffer(const VmmBuffer&) = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;
    VmmBuffer(VmmBuffer&& o) noexcept
        : range(std::move(o.range)), base(o.base), reserved_bytes(o.reserved_bytes),
          mapped_bytes(o.mapped_bytes), gran(o.gran), dev(o.dev), copy_mode(o.copy_mode) {
        o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0; o.copy_mode = false;
    }
    VmmBuffer& operator=(VmmBuffer&& o) noexcept {
        if (this != &o) {
            release();
            range = std::move(o.range);
            base = o.base; reserved_bytes = o.reserved_bytes;
            mapped_bytes = o.mapped_bytes; gran = o.gran; dev = o.dev; copy_mode = o.copy_mode;
            o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0; o.copy_mode = false;
        }
        return *this;
    }
};

// ---- Small RAII CUDA Helpers ----

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count_ = 0;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable) {
        reset();
        if (count == 0) return;
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
        count_ = count;
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr; }
    size_t count() const { return count_; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

// ---- Cleanroom Type & KV Format Converters ----

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline kernels::KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return kernels::KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return kernels::KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return kernels::KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return kernels::KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return kernels::KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return kernels::KvCacheFmt::NvFp4;
        default:            return kernels::KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(__half);
    }
}

inline int width_to_graph_idx(int W) noexcept {
    switch (W) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

inline int batch_bucket_idx(int B_pad) noexcept {
    switch (B_pad) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

// ---- Small Device Utility Kernels ----

__global__ void k_scale_f32(float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void k_scale_f32_dev(float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
}

__global__ void k_interleave_kv_rows(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kv_out, int T, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || c >= kv_dim) return;
    const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
    const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
    kv_out[dst_row + c] = k[src_off];
    kv_out[dst_row + kv_dim + c] = v[src_off];
}

__global__ void __launch_bounds__(256) k_fp8_amax_reduce(
    const float* __restrict__ x, int64_t n, uint32_t* __restrict__ d_amax_u32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            // IEEE-754 non-negative floats are strictly monotonic under uint32 atomicMax.
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

enum class ActBufFormat { Invalid, Fp16, Bf16, Fp8, NvFp4, MxFp8, NvFp4Lt };
enum class LogitMode { None, LastRaw, AllRaw, LastGreedyArgmax, AllGreedyArgmax };

struct DeviceWorkspace {
    static constexpr size_t kTileDeqPanelBytes = 16ull * 1024ull * 1024ull; // baseline 16 MiB x 2 = 32 MiB
    static constexpr size_t kLtWsBytes = 8ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 64;

    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool is_uma = false;
    bool has_wmma = false;
    GlimmerArchClass arch_class = GlimmerArchClass::Unknown;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    CudaEventGuard ev_tok_h2d;
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
    rocblas_handle rb_handle = nullptr;
    __half* rb_c_f16 = nullptr;
    size_t rb_c_f16_elems = 0;
    __half* gemm_attn_qp16 = nullptr;  // FP16 packed queries for GLIMMER_GEMM_ATTN_FP16
    rocblas_tuning::Table rb_tuning;  // GLIMMER_ROCBLAS_TUNING solution table (empty unless loaded)
    rocblas_tuning::Table rb_attn_tuning;      // GLIMMER_ATTN_ROCBLAS_TUNING (FP32 scores + values)
    rocblas_tuning::Table rb_attn_tuning_f16;  // GLIMMER_ATTN_ROCBLAS_TUNING_F16 (FP16 scores)
#endif
    // Zero-BLAS cleanroom HIP backend (native Wave32 WMMA + tiled dense GEMMs).

    // Dynamic tile dequantization pool (32 MiB double-buffered)
    uint8_t* tile_deq_buf = nullptr;
    size_t tile_deq_pool_bytes = 2ull * kTileDeqPanelBytes;
    size_t tile_deq_panel_bytes = kTileDeqPanelBytes;
    uint32_t* d_amax_u32 = nullptr;
    float* d_act_scale = nullptr;
    int32_t* d_tok_ids = nullptr; // [max(kMaxChunk, 64)] token IDs for zero-copy GPU embedding gather

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (holds stacked K+V [max_t, 512] or draft K [max_t, 1024])
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* attn_tail = nullptr;       // unused Arena A tail past attn_out (GEMM prefill attention state)
    size_t attn_tail_floats = 0;
    size_t arena_b_floats = 0;        // Arena B capacity (GEMM prefill attention score tile)
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    void*  ffn_q8_1 = nullptr;  // [3, (I+31)/32] dedicated non-aliasing Q8_1 buffer for T=1..3 fused SwiGLU->down
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr; // [max_logit_rows]
    kernels::DraftCand* topk_part = nullptr; // 2-stage argmax & topk16 scratch
    uint8_t* topk_part_cnt = nullptr;        // [15 * 16] valid candidate counts per topk16 split
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // shared activation scratch: Q8_1 / FP16 / BF16 / FP8
    __half* x_f16 = nullptr;
    bool q8_1_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool nvfp4_act_has_dyn_scale = false;

    // Hybrid CPU+GPU FFN overlapped execution resources (allocated only if any layer on this device is split)
    bool has_hybrid_ffn = false;
    cudaStream_t copy_out_stream = nullptr;
    cudaStream_t copy_in_stream = nullptr;
    CudaEventGuard ev_x_ready;
    CudaEventGuard ev_d2h_done;
    CudaEventGuard ev_h2d_done;
    CudaEventGuard ev_h2d_slot_done[2];
    CudaEventGuard ev_cpu_y_consumed[2];
    bool slot_h2d_pending[2] = {false, false};
    bool slot_y_consumed_pending[2] = {false, false};
    float* d_y_cpu[2] = {nullptr, nullptr}; // 2 private non-aliased [kMaxChunk, H] device slots
    PinnedBuf<float> h_ffn_x[2];
    PinnedBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;

    // DFlash-2 tap & scratch buffers (only on draft / tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // aliases Arena B
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, selector_rank]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15]
    float* df_cand_q = nullptr; // [15, 16]
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16]
    int32_t* df_anchor = nullptr; // [1]
    int* df_d_kv_len = nullptr; // [1]

    // Solo KV caches per layer on this device (when !paged_batch_active)
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;

    // Paged batching KV pools (single GPU, when paged_batch_active)
    std::vector<void*> batch_swa_k;      // [n_layers] non-null for SWA layers: [parallel_slots * batch_swa_cap]
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;   // [n_global_layers] [total_phys_pages * 64]
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;    // [parallel_slots * max_pages_per_slot]
    int32_t* d_slot_ids = nullptr;       // [64] fixed decode batch slot ids
    int32_t* d_slot_pos = nullptr;       // [64] fixed decode batch slot positions
    int32_t* d_prefill_slot_ids = nullptr; // [kMaxChunk] paged prefill slot ids
    int32_t* d_prefill_slot_pos = nullptr; // [kMaxChunk] paged prefill positions
    int32_t* d_batch_argmax = nullptr;   // [64] fixed decode argmax output

    // Split-KV + TC16 Split-K scratch
    float* kv_part_o = nullptr;
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;

    // Draft KV ring buffers
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        const bool any_gpu = (stream || copy_out_stream || copy_in_stream ||
                              ev_emb_h2d || ev_tok_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty());
        if (any_gpu) cudaSetDevice(dev);

        ev_emb_h2d.reset();
        ev_tok_h2d.reset();
        ev_x_ready.reset();
        ev_d2h_done.reset();
        ev_h2d_done.reset();
        ev_h2d_slot_done[0].reset();
        ev_h2d_slot_done[1].reset();
        ev_cpu_y_consumed[0].reset();
        ev_cpu_y_consumed[1].reset();
        h_ffn_x[0].reset();
        h_ffn_x[1].reset();
        h_ffn_y[0].reset();
        h_ffn_y[1].reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (copy_out_stream) { cudaStreamDestroy(copy_out_stream); copy_out_stream = nullptr; }
        if (copy_in_stream) { cudaStreamDestroy(copy_in_stream); copy_in_stream = nullptr; }
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
        if (rb_handle) { rocblas_destroy_handle(rb_handle); rb_handle = nullptr; }
#endif
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Pre-scan GGUF tensor byte counts so plan_glimmer_placement() gets exact per-layer sizes before GPU upload.
void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float); // norm vectors
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

struct BatchSlotRuntime {
    bool active = false;
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    uint64_t ze_seed = 42ULL;
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens; // prompt + generated tokens held in this slot
    int64_t swa_oldest = 0;          // earliest token still intact in this slot's SWA ring
};

} // namespace

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;   // Wide-64 linear suffix max verify width
    static constexpr int kGraphWidthCount = 7;  // W in {1, 2, 4, 8, 16, 32, 64}
    static constexpr int kBatchBucketCount = 7; // B in {1, 2, 4, 8, 16, 32, 64}

    // Idle-miner loan: evict a set of non-repacked weights to free VRAM
    // for the miner, restore them from the GGUF on return. Only valid
    // when the engine runs on a single GPU with weight slabs disabled
    // (GLIMMER_WEIGHT_SLABS=0) so every tensor owns its own allocation.
    // The loan is a true free: the library reuses the VRAM via its own
    // OpenCL/HIP allocations, not a loaned pointer.
    struct LoanedTensor {
        GpuMatrix* mat = nullptr;
        std::string tensor_name;
        int device = 0;
        size_t bytes = 0;
        void* old_ptr = nullptr;  // allocation freed on eviction, kept for accounting
    };
    std::vector<LoanedTensor> loaned_;
    bool loan_active_ = false;

    GlimmerEngineOptions options;
    GlimmerModelData model;
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    kernels::KvCacheFmt global_kv_fmt = kernels::KvCacheFmt::Fp16;
    kernels::KvCacheFmt swa_kv_fmt = kernels::KvCacheFmt::Fp16;
    bool elastic = false;
    bool elastic_copy = false;   // elastic global KV grows by copy (HIP without VMM): KV base pointers move
    bool kv_static_fallback = false; // the full KV was allocated at start because it would not fit later
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;

    int kMaxChunk = 256;
    int kv_splits_t1 = 64;
    int kv_splits_t16 = 32;
    // RDNA2: token count from which a projection goes through the rocBLAS FP16 tile path instead of the
    // DP4A multi-token GEMV.  Measured on gfx1030 (30B IQ3_S mix): rocBLAS costs ~0.6 s per chunk plus
    // ~2 ms per token; the DP4A GEMV ~30 ms plus ~5.5 ms per token once the IQ* weights are repacked
    // (cross at ~190 tokens) and ~9 ms per token on the native IQ* layouts (cross below 100).
    // GLIMMER_RDNA2_ROCBLAS_MIN_T pins it.
    int rdna2_rocblas_min_t = 64;
    bool rdna2_rocblas_min_t_fixed = false;
    size_t iq_repack_candidates = 0;

    void update_rdna2_rocblas_min_t() noexcept {
        if (rdna2_rocblas_min_t_fixed) return;
        const bool mostly_repacked = iq_repack_candidates > 0 &&
                                     repacked_entries.size() * 5u >= iq_repack_candidates * 4u;
        rdna2_rocblas_min_t = mostly_repacked ? 176 : 64;
    }
    bool use_fast_exp2 = false;
    bool disable_tc16 = false;
    bool use_fp8_prefill = false;
    bool use_nvfp4_prefill = true;
    bool use_suffix = true;
    bool use_ze_spec = false;
    int draft_offer_k = 15;
    int tc16_bm_mode = 0;
    bool prof_ops = false;
    bool prof_rounds = false;
    const bool tap_pinned = (std::getenv("GLIMMER_TAP_PINNED") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_TAP_PINNED")) != 0);
    const bool enable_kv_flash_fp32 = (std::getenv("GLIMMER_KV_FLASH_FP32") != nullptr &&
                                       std::atoi(std::getenv("GLIMMER_KV_FLASH_FP32")) != 0);
    // RDNA2 rocBLAS matrix-multiply prefill attention (exact FP32). 0 = off, 1 = global layers only,
    // 2 = global + sliding-window layers (default). Only used for solo chunks of >= kGemmAttnMinT rows.
    const int gemm_attn_mode = (std::getenv("GLIMMER_GEMM_ATTN") != nullptr)
                                   ? std::clamp(std::atoi(std::getenv("GLIMMER_GEMM_ATTN")), 0, 2) : 2;
    // Opt-in FP16 prefill attention (GLIMMER_GEMM_ATTN_FP16=1, default off): Q/K/V, scores and
    // probabilities in FP16 via rocBLAS HSH with FP32 accumulate; the online-softmax state
    // (o, m, lsum) stays FP32. Changes attention rounding vs the exact FP32 path.
    const bool gemm_attn_fp16 = (std::getenv("GLIMMER_GEMM_ATTN_FP16") != nullptr &&
                                 std::atoi(std::getenv("GLIMMER_GEMM_ATTN_FP16")) != 0);
    // GLIMMER_GEMM_ATTN_DEBUG: 1 = time the path, 2 = also recompute every layer-chunk with the tiled
    // kernel on the same inputs and report the difference (the tiled result is the one kept).
    const int gemm_attn_debug_level = (std::getenv("GLIMMER_GEMM_ATTN_DEBUG") != nullptr)
                                          ? std::atoi(std::getenv("GLIMMER_GEMM_ATTN_DEBUG")) : 0;
    const bool gemm_attn_debug = (gemm_attn_debug_level != 0);
    const bool gemm_attn_verify = (gemm_attn_debug_level >= 2);
    std::vector<float> gemm_verify_a, gemm_verify_b;
    double gemm_verify_max_diff[3] = {0.0, 0.0, 0.0};   // [0] global prefill, [1] sliding-window prefill, [2] decode
    double gemm_verify_max_ref[3] = {0.0, 0.0, 0.0};
    double gemm_verify_sq_diff[3] = {0.0, 0.0, 0.0};
    double gemm_verify_sq_ref[3] = {0.0, 0.0, 0.0};
    // Decode widths (< kGemmAttnMinT rows) take the matrix-multiply path on the global layers once the
    // context reaches this many tokens; the two paths cost the same near 16k and the split kernels win
    // below that. 0 turns it off.
    const int gemm_dec_min_ctx = (std::getenv("GLIMMER_GEMM_DEC_MIN_CTX") != nullptr)
                                     ? std::max(0, std::atoi(std::getenv("GLIMMER_GEMM_DEC_MIN_CTX"))) : 24576;
    static constexpr int kGemmDecSlice = 1024;      // keys per slice of the batched value product
    static constexpr int kGemmDecMaxTile = 65536;   // keys per score tile
    static constexpr int kGemmAttnMinT = 96;
    int solo_pos0 = 0;                // host mirror of d_pos for the solo forward in flight
    double gemm_attn_ms[3] = {0.0, 0.0, 0.0};   // debug wall time, same buckets as gemm_verify_*
    long long gemm_attn_calls[3] = {0, 0, 0};

    void report_gemm_attn_debug() {
        if (!gemm_attn_debug) return;
        if (gemm_attn_calls[0] + gemm_attn_calls[1] + gemm_attn_calls[2] > 0) {
            std::fprintf(stderr,
                         "[glimmer] gemm-attn: global %.1f ms over %lld layer-chunks, sliding-window %.1f ms over "
                         "%lld layer-chunks, decode %.1f ms over %lld layer-rounds\n",
                         gemm_attn_ms[0], gemm_attn_calls[0], gemm_attn_ms[1], gemm_attn_calls[1],
                         gemm_attn_ms[2], gemm_attn_calls[2]);
        }
        static const char* const kNames[3] = {"global", "sliding-window", "decode"};
        for (int k = 0; k < 3; ++k) {
            if (gemm_attn_verify && gemm_verify_sq_ref[k] > 0.0) {
                std::fprintf(stderr,
                             "[glimmer] gemm-attn verify (%s): max |diff| %.3g, max |tiled| %.3g, rms diff / rms tiled %.3g\n",
                             kNames[k], gemm_verify_max_diff[k], gemm_verify_max_ref[k],
                             std::sqrt(gemm_verify_sq_diff[k] / gemm_verify_sq_ref[k]));
            }
            gemm_attn_ms[k] = 0.0;
            gemm_attn_calls[k] = 0;
            gemm_verify_max_diff[k] = gemm_verify_max_ref[k] = 0.0;
            gemm_verify_sq_diff[k] = gemm_verify_sq_ref[k] = 0.0;
        }
    }

    // True when a solo forward of T rows starting at pos0 takes the matrix-multiply decode attention
    // (such a forward must not run from a captured graph: the multiply sizes follow the context).
    bool gemm_decode_applies(int T, int pos0) const noexcept {
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
        const auto& cfg = model.cfg;
        return gemm_attn_mode != 0 && gemm_dec_min_ctx > 0 && T >= 1 && T < kGemmAttnMinT &&
               pos0 + T >= gemm_dec_min_ctx && model.num_gpus == 1 && !paged_batch_active &&
               ws[0].rb_handle != nullptr && global_kv_mode == KvMode::Q8_0 &&
               cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128;
#else
        (void)T; (void)pos0;
        return false;
#endif
    }
    const bool enable_sm61_dp4a = (std::getenv("GLIMMER_SM61_DP4A") != nullptr &&
                                   std::atoi(std::getenv("GLIMMER_SM61_DP4A")) != 0);
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }

    SuffixDrafter suffix;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching state
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> 0..n_global_layers-1 or -1 for SWA
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    SharedKvPageCore kv_pool;
    TieredKvTracker tiered_kv;
    uint64_t batch_fence = 1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    PinnedBuf<int32_t> h_slot_ids;
    PinnedBuf<int32_t> h_slot_pos;
    PinnedBuf<int32_t> h_batch_tokens;
    std::vector<int32_t> h_prefill_slot_ids;
    std::vector<int32_t> h_prefill_slot_pos;

    // Host selector pinned staging (~17 KiB D2H + ~1 KiB H2D)
    PinnedBuf<kernels::DraftCand> h_df_cands;
    PinnedBuf<uint8_t> h_df_cand_cnt;
    PinnedBuf<float> h_df_gate;
    PinnedBuf<int32_t> h_df_ids_sel;
    PinnedBuf<float> h_df_cand_q_sel;

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];          // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft
    OpStat qtype_stats[64];      // indexed by qtype (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;
    // Prefill phase profile (GLIMMER_PREFILL_PROFILE=1): event-timed segments of
    // forward_target_body for chunks of >= 96 rows. 0=qkvg 1=attn(+kv write)
    // 2=wo 3=ffn+norms 4=chunk total. Off by default; no behaviour change.
    bool pf_profile = false;
    double pf_ms[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    long long pf_calls[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    CudaEventGuard pf_ev_s[9], pf_ev_e[9];
    bool pf_ev_ready = false;
    void pf_seg(int cat, bool start, cudaStream_t stream) {
        if (!pf_profile) return;
        if (!pf_ev_ready) {
            for (int i = 0; i < 9; ++i) { pf_ev_s[i].create(0); pf_ev_e[i].create(0); }
            pf_ev_ready = true;
        }
        if (start) { cudaEventRecord(pf_ev_s[cat].get(), stream); return; }
        cudaEventRecord(pf_ev_e[cat].get(), stream);
        cudaEventSynchronize(pf_ev_e[cat].get());
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, pf_ev_s[cat].get(), pf_ev_e[cat].get());
        pf_ms[cat] += ms; ++pf_calls[cat];
    }
    void report_pf_profile() {
        if (!pf_profile) return;
        const char* names[9] = {"qkvg", "attn", "wo", "ffn+norms", "chunk_total", "dequant", "gemm", "ffn_gate_up", "ffn_down"};
        for (int i = 0; i < 9; ++i)
            std::fprintf(stderr, "[PREFILL-PROFILE] %s %.1f ms over %lld calls\n", names[i], pf_ms[i], pf_calls[i]);
        for (int i = 0; i < 9; ++i) { pf_ms[i] = 0; pf_calls[i] = 0; }
    }

    // Compact modulo ring capacities (no power-of-2 4096 rounding)
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;

    // Universal exact 2-stage bit-plane LM head (on tail device model.num_gpus - 1)
    bool use_bitplane_head = false;

    // Zero-copy host-mapped token_embd table for GPU batched embedding gather
    void* d_emb_table = nullptr;
    bool emb_table_registered = false;
    PinnedBuf<int32_t> h_tok_ids;
    bool h_tok_busy = false;

    DeviceWorkspace ws[2];
    PinnedBuf<float> h_emb;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    size_t pen_cap = 0;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;

    // Solo prompt prefix cache state
    std::vector<int32_t> cached_prompt;
    bool kv_corrupted = false;

    // Priority-ordered lossless VRAM-headroom IQ* -> zero-LUT repacking registry (with dynamic KV-growth eviction)
    std::string target_gguf_path;
    struct RepackEntry {
        GpuMatrix* mat = nullptr;
        std::string tensor_name;
        int device = 0;
        int orig_qtype = 0;
        int repacked_qtype = 0;
        size_t orig_bytes = 0;
        size_t repacked_bytes = 0;
        int priority = 0;
    };
    std::vector<RepackEntry> repacked_entries;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    // Dual-GPU synchronization & staging
    PinnedBuf<float> h_stage_res;
    bool p2p_ok = false;
    CudaEventGuard ev_tap[2];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;
    CudaEventGuard ev_stage_h2d[2];
    int stage_h2d_dev = -1;
    bool stage_h2d_pending = false;

    // CUDA Graphs: solo per-width W in {1, 2, 4, 8, 16, 32, 64}, draft, and batched decode B in {1, 2, 4, 8, 16, 32, 64}
    // State: 0 = cold (eager warmup to populate cuBLASLt caches), 1 = warm (capture+launch), 2 = captured/attempted.
    cudaGraphExec_t graph_greedy_no_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_taps_state[kGraphWidthCount] = {};
    cudaGraph_t graph_verify16_raw = nullptr;
    cudaGraphExec_t graph_raw_no_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraph_t graph_draft_raw = nullptr;
    uint8_t graph_draft_state = 0;
    cudaGraph_t graph_tap_ingest16_raw = nullptr;
    bool graph_tap_ingest16_tried = false;
    bool cond_loop_tried = false;
    cudaGraphExec_t graph_batch_greedy[kBatchBucketCount] = {};
    uint8_t graph_batch_greedy_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_raw[kBatchBucketCount] = {};
    uint8_t graph_batch_raw_state[kBatchBucketCount] = {};
    PinnedBuf<int32_t> h_df_anchor;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) impl->invalidate_cache();
        }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        swa_ckpts.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const noexcept {
        return w.has_wmma && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace&) const noexcept {
        return false;
    }

    bool can_gpu_embed() const noexcept {
        const int qt = model.tok_embd.qtype;
        return d_emb_table != nullptr && (qt == 0 || qt == 1 || qt == 8 || qt == 30) &&
               (qt != 8 || (model.cfg.n_embd >= 32 && (model.cfg.n_embd & 31) == 0));
    }

    bool will_use_nvfp4_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_mxfp8_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_fp4_tc(const DeviceWorkspace&, const GpuMatrix&, int) const noexcept {
        return false;
    }

    bool use_rdna2_dp4a_proj(const DeviceWorkspace& w, int T) const noexcept {
        if (w.has_wmma) return false;
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
        if (w.rb_handle != nullptr && T >= rdna2_rocblas_min_t) return false;
#endif
        return true;
    }

    // True when a T-token projection leaves the DP4A GEMV for the rocBLAS FP16 tile path (RDNA2 only).
    bool rdna2_uses_rocblas_at(const DeviceWorkspace& w, int T) const noexcept {
        return !w.has_wmma && !use_rdna2_dp4a_proj(w, T);
    }

    bool will_use_q8_1_proj(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                            bool is_batched_decode) const noexcept {
        if (is_float_qtype(mat.qtype) || ((mat.n_in & 31) != 0)) return false;
        if (mat.nvfp4_prepacked) return T <= 7;
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_fp4_tc(w, mat, T)) return false;
        return (T <= 16) || use_rdna2_dp4a_proj(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)));
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        h_emb_busy = false;
    }

    void wait_h_tok() {
        if (!h_tok_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_tok_h2d.get()));
        h_tok_busy = false;
    }

    void note_target_kv_write(int pos0, int T) {
        if (target_swa_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - target_swa_ring_cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    // ---- Sliding-window checkpoints (one request slot, one GPU) ------------------------------------
    // The sliding-window layers keep a ring of the last sw_win + chunk positions only, so the prefix
    // cache could resume a request only when it diverged inside that ring.  A follow-up after a long
    // reply, an edited history or a compressed context diverges earlier, and the whole prompt was read
    // again although the global layers still hold every position.  A checkpoint is the ring's last
    // sw_win positions of every sliding-window layer, copied to RAM: one every swa_ckpt_every prompt
    // tokens and one a token before each prompt's end.  Restoring it puts the ring back as it was when
    // the context ended there, byte for byte, and the request resumes at that position.
    struct SwaCkpt {
        int pos = 0;                // rows of positions [pos - n, pos)
        int n = 0;
        std::vector<uint8_t> data;  // per sliding-window layer: n rows of K, then n rows of V
    };
    static constexpr int kSwaCkptMinPos = 4096;
    std::vector<SwaCkpt> swa_ckpts; // ascending pos; all on the lineage of cached_prompt
    bool swa_ckpt_on = true;
    int swa_ckpt_every = 16384;
    int swa_ckpt_max = 24;
    bool swa_ckpt_debug = false;
    // Denser spacing at the start of the context: an edited or compressed history usually diverges
    // just past the system prompt and tool schemas, far before the first regular checkpoint.
    static constexpr int kSwaCkptDenseEvery = 4096;
    static constexpr int kSwaCkptDenseUntil = 32768;

    // True when the chunk that ended at `pos` crossed a checkpoint boundary.
    bool swa_ckpt_due(int pos, int chunk) const {
        if (swa_ckpt_every <= 0) return false;
        const int step = (pos <= kSwaCkptDenseUntil) ? std::min(swa_ckpt_every, kSwaCkptDenseEvery)
                                                     : swa_ckpt_every;
        return (pos / step) != ((pos - chunk) / step);
    }

    bool swa_ckpt_usable() const {
        return swa_ckpt_on && model.num_gpus == 1 && !paged_batch_active &&
               target_swa_ring_cap > 0 && target_sw_win > 0;
    }

    size_t swa_ckpt_bytes(int n) const {
        const auto& cfg = model.cfg;
        size_t layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) layers += (cfg.sw_pattern[l] != 0) ? 1 : 0;
        return layers * 2 * static_cast<size_t>(n) * kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
    }

    // Copies rows [pos - n, pos) of every sliding-window layer between the ring and `buf`.
    void swa_ckpt_copy(int pos, int n, uint8_t* buf, bool to_host) {
        const auto& cfg = model.cfg;
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        const size_t rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const int cap = target_swa_ring_cap;
        const int slot0 = kernels::sw_slot_fast(pos - n, cap, kernels::sw_pow2_mask(cap));
        const int run1 = std::min(n, cap - slot0);
        size_t off = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            for (int kv = 0; kv < 2; ++kv) {
                uint8_t* ring = (swa_kv_mode == KvMode::Fp16)
                    ? reinterpret_cast<uint8_t*>(kv == 0 ? w.cache_k[l] : w.cache_v[l])
                    : reinterpret_cast<uint8_t*>(kv == 0 ? w.cache_k8[l] : w.cache_v8[l]);
                const int slots[2] = {slot0, 0};
                const int rows[2] = {run1, n - run1};
                for (int r = 0; r < 2; ++r) {
                    if (rows[r] <= 0) continue;
                    uint8_t* dev = ring + static_cast<size_t>(slots[r]) * rb;
                    const size_t bytes = static_cast<size_t>(rows[r]) * rb;
                    if (to_host) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(buf + off, dev, bytes, cudaMemcpyDeviceToHost, w.stream));
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dev, buf + off, bytes, cudaMemcpyHostToDevice, w.stream));
                    }
                    off += bytes;
                }
            }
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
    }

    // Saves the ring as it is for a context ending at `pos` (at most the current end; its rows must
    // still be in the ring).
    void save_swa_ckpt(int pos) {
        if (!swa_ckpt_usable() || pos < kSwaCkptMinPos) return;
        const int n = std::min(pos, target_sw_win);
        if (static_cast<int64_t>(pos) - n < target_swa_oldest) return;
        for (const auto& c : swa_ckpts) {
            if (c.pos == pos) return;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream)); // so the time below is the copy alone
        const double t0 = now_sec();
        SwaCkpt c;
        c.pos = pos;
        c.n = n;
        c.data.resize(swa_ckpt_bytes(n));
        swa_ckpt_copy(pos, n, c.data.data(), true);
        const size_t bytes = c.data.size();
        auto at = swa_ckpts.begin();
        while (at != swa_ckpts.end() && at->pos < pos) ++at;
        swa_ckpts.insert(at, std::move(c));
        // Over the limit: drop the one whose loss leaves the smallest gap, never the newest.
        while (static_cast<int>(swa_ckpts.size()) > std::max(1, swa_ckpt_max)) {
            size_t drop = 0;
            int64_t best_gap = std::numeric_limits<int64_t>::max();
            for (size_t i = 0; i + 1 < swa_ckpts.size(); ++i) {
                const int64_t lo = (i == 0) ? 0 : swa_ckpts[i - 1].pos;
                const int64_t gap = static_cast<int64_t>(swa_ckpts[i + 1].pos) - lo;
                if (gap < best_gap) { best_gap = gap; drop = i; }
            }
            swa_ckpts.erase(swa_ckpts.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        if (swa_ckpt_debug) {
            std::fprintf(stderr, "[glimmer] sliding-window checkpoint at %d (%.1f MiB, %.1f ms, %zu kept)\n",
                         pos, static_cast<double>(bytes) / (1024.0 * 1024.0), (now_sec() - t0) * 1000.0,
                         swa_ckpts.size());
        }
    }

    void drop_swa_ckpts_after(int pos) {
        while (!swa_ckpts.empty() && swa_ckpts.back().pos > pos) swa_ckpts.pop_back();
    }

    // Restores the newest checkpoint at or before `max_pos`; returns its position, 0 when there is none.
    int restore_swa_ckpt(int max_pos) {
        if (!swa_ckpt_usable()) return 0;
        const SwaCkpt* best = nullptr;
        for (const auto& c : swa_ckpts) {
            if (c.pos <= max_pos) best = &c;
        }
        if (best == nullptr) return 0;
        swa_ckpt_copy(best->pos, best->n, const_cast<uint8_t*>(best->data.data()), false);
        target_swa_oldest = static_cast<int64_t>(best->pos) - best->n;
        return best->pos;
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, uint8_t& state, Fn&& body,
                              cudaGraph_t* out_raw_graph = nullptr,
                              bool warmup_first = false) {
        if (state == 0 && warmup_first) {
            // Run 1 eager pass first so cuBLASLt heuristic caches & lazy modules initialize outside capture.
            state = 1;
            body();
            return true;
        }
        if (state < 2) {
            state = 2;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    if (inst_err != cudaSuccess) {
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d instantiate failed err=%d\n", dev, int(inst_err));
                        }
                        cudaGetLastError();
                        cudaGraphDestroy(g);
                        exec = nullptr;
                    } else if (exec) {
                        // On Windows WDDM HIP, hipGraphUpload may return hipErrorNotSupported;
                        // hipGraphLaunch uploads lazily on first launch, so NEVER destroy exec if upload fails!
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                        }
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d CAPTURED ok (upload=%d)\n", dev, int(up_err));
                        }
                        if (out_raw_graph != nullptr) {
                            if (*out_raw_graph) cudaGraphDestroy(*out_raw_graph);
                            *out_raw_graph = g;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    } else {
                        cudaGraphDestroy(g);
                    }
                } else {
                    const auto end_err = cudaGetLastError();
                    if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                        std::fprintf(stderr, "[glimmer][graph] dev=%d endCapture failed err=%d\n", dev, int(end_err));
                    }
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    explicit Impl(const GlimmerEngineOptions& opts)
        : options(opts),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          use_kv_split(std::getenv("GLIMMER_KV_SPLIT") == nullptr ||
                       std::atoi(std::getenv("GLIMMER_KV_SPLIT")) != 0),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          use_fast_exp2(opts.fast_exp2 ||
                        (std::getenv("GLIMMER_FAST_EXP2") != nullptr &&
                         std::atoi(std::getenv("GLIMMER_FAST_EXP2")) != 0)),
          disable_tc16(opts.disable_tc16 ||
                       (std::getenv("GLIMMER_NO_TC16") != nullptr &&
                        std::atoi(std::getenv("GLIMMER_NO_TC16")) != 0)),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          prof_ops(opts.profile_ops ||
                   (std::getenv("GLIMMER_PROFILE_OPS") != nullptr &&
                    std::atoi(std::getenv("GLIMMER_PROFILE_OPS")) != 0)),
          prof_rounds(opts.profile_rounds || (std::getenv("GLIMMER_PROFILE") != nullptr)),
          pf_profile((std::getenv("GLIMMER_PREFILL_PROFILE") != nullptr &&
                      std::atoi(std::getenv("GLIMMER_PREFILL_PROFILE")) != 0)) {

        if (opts.gpus != 1 && opts.gpus != 2) {
            throw std::runtime_error("strata-glimmer supports --gpus 1 or 2");
        }
        if (parallel_slots > 1 && opts.gpus > 1) {
            throw std::runtime_error("Multi-request continuous batching (--parallel > 1) requires --gpus 1");
        }
        // Sliding-window checkpoints: GLIMMER_SWA_CKPT=0 off; _EVERY tokens between the periodic ones
        // (0: only at prompt ends); _MAX kept in RAM; _DEBUG=1 prints each one.
        if (const char* e = std::getenv("GLIMMER_SWA_CKPT"); e && *e) swa_ckpt_on = (std::atoi(e) != 0);
        if (const char* e = std::getenv("GLIMMER_SWA_CKPT_EVERY"); e && *e) swa_ckpt_every = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("GLIMMER_SWA_CKPT_MAX"); e && *e) swa_ckpt_max = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("GLIMMER_SWA_CKPT_DEBUG"); e && *e) swa_ckpt_debug = (std::atoi(e) != 0);
        // Match T=1 and T=16 Global KV split count (32) on <= 32K contexts for tighter greedy parity.
        kv_splits_t1 = (max_ctx <= 32768) ? 32 : 64;
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T1"); e && *e) {
            kv_splits_t1 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T16"); e && *e) {
            kv_splits_t16 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_RDNA2_ROCBLAS_MIN_T"); e && *e) {
            rdna2_rocblas_min_t = std::max(17, std::atoi(e));
            rdna2_rocblas_min_t_fixed = true;
        }
        if (const char* e = std::getenv("GLIMMER_SPEC_MODE");
            e && (std::strcmp(e, "ze") == 0 || std::strcmp(e, "ZE") == 0)) {
            use_ze_spec = true;
        }
        if (const char* e = std::getenv("GLIMMER_TC16_BM"); e && *e) {
            const int v = std::atoi(e);
            if (v == 16 || v == 32 || v == 64) tc16_bm_mode = v;
        }

        // GLIMMER_VRAM_DEBUG=1: print device 0's free VRAM after each start-up stage.
        const bool vram_debug = (std::getenv("GLIMMER_VRAM_DEBUG") != nullptr &&
                                 std::atoi(std::getenv("GLIMMER_VRAM_DEBUG")) != 0);
        auto vram_note = [&](const char* stage) {
            if (!vram_debug) return;
            size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(0) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            std::fprintf(stderr, "[glimmer][vram] %-22s free=%8.1f MiB of %.1f MiB (weights=%.1f MiB workspace=%.1f MiB)\n",
                         stage, static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(total_b) / (1024.0 * 1024.0),
                         static_cast<double>(model.vram_bytes[0]) / (1024.0 * 1024.0),
                         static_cast<double>(ws[0].alloc_bytes) / (1024.0 * 1024.0));
        };

        // 1. Probe CUDA devices & Host RAM for whole-PC placement planning.
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " CUDA device(s) available");
        }

        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;

        for (int d = 0; d < opts.gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            size_t free_b = 0, total_b = 0;
            GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const bool is_uma_dev = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            if (d == 0) {
                preq.sm_major = prop.major;
                preq.sm_minor = prop.minor;
                preq.sm_count = prop.multiProcessorCount;
                preq.is_uma = is_uma_dev;
                preq.arch_override = classify_hip_arch(prop.gcnArchName, is_uma_dev);
            }
            const uint64_t res_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), is_uma_dev);
            const uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + res_b);
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        const GlimmerPlacementPlan plan = plan_glimmer_placement(preq);

        // Elastic global KV default: an explicit --elastic wins, then GLIMMER_ELASTIC=0|1, then ON for one
        // discrete RDNA2 card serving one slot.  There the static global KV pool of a large --ctx takes the
        // VRAM the lossless IQ repack needs, and the repack is what decides decode speed.
        if (!opts.elastic_explicit) {
            if (const char* e = std::getenv("GLIMMER_ELASTIC"); e && *e) {
                elastic = (std::atoi(e) != 0);
            } else if (plan.arch == GlimmerArchClass::Rdna2 && !preq.is_uma &&
                       opts.gpus == 1 && parallel_slots == 1) {
                elastic = true;
            }
        }

        // 2. Resolve final runtime options (honoring explicit user overrides over Auto).
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        if (opts.swa_kv_mode != KvMode::Auto) {
            swa_kv_mode = opts.swa_kv_mode;
        } else {
            // Honor planner auto SWA KV format (Q8_0 automatically at C >= 32 or high-C VRAM pressure).
            swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        }
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        // Prefill chunk size (honor planner dynamic chunk 256/1024/2048/4096; always >= 64 for C64).
        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 4096);
        } else if (const char* e = std::getenv("GLIMMER_PREFILL_CHUNK"); e && *e) {
            kMaxChunk = std::clamp(std::atoi(e), 64, 8192);
        } else {
            const int min_auto_chunk = (parallel_slots > 1 && parallel_slots < 16) ? 256 : 64;
            kMaxChunk = std::clamp(plan.prefill_chunk, min_auto_chunk, 4096);
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));

        // Suffix Lookahead policy (default ON standalone & chained unless explicitly disabled).
        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            const char* es = std::getenv("GLIMMER_SUFFIX");
            use_suffix = (es == nullptr || std::atoi(es) != 0);
        }

        use_fp8_prefill = false;
        use_nvfp4_prefill = false;

        // Host-RAM DFlash-2 selector & CPU FFN load options.
        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            for (int l = 0; l < kGlimmerLayers; ++l) load_opts.cpu_ffn_groups[l] = g;
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }

        const int split_override = (opts.split_layer > 0)
                                       ? opts.split_layer
                                       : ((opts.gpus == 2) ? plan.split_layer : 0);

        // 3. Load optional CPU vision encoder & image caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on CPU/RAM: %s (image_size=%d, proj_dim=%d)\n",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }

        // 4. Load target (+ optional DFlash-2 draft) weights with placement options.
        vram_note("before weights");
        model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);
        vram_note("after weights");
        consolidate_static_weights();
        vram_note("after weight slabs");

        // 5. Validate loaded model dimensions & contracts.
        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.qtype >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.qtype), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }

        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0 || dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer invalid draft sliding_window or target_layers");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16 ||
                dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer invalid draft selector/mask parameters");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
            if (model.df_sel_pred.qtype != 30 || model.df_sel_succ.qtype != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (qtype=30) draft selector tables");
            }
            if (model.selector_on_host) {
                if (!model.h_sel_pred || !model.h_sel_succ) {
                    throw std::runtime_error("strata-glimmer host_selector active but pinned selector tables null");
                }
                host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                h_df_cands.alloc(15u * 16u);
                h_df_cand_cnt.alloc(15u);
                h_df_gate.alloc(15u * static_cast<size_t>(dc.selector_rank));
                h_df_ids_sel.alloc(static_cast<size_t>(kMaxDraft));
                h_df_cand_q_sel.alloc(15u * 16u);
            }
        }

        // 6. Inspect CPU FFN splits & spin up HostFfnPool if any layer is split.
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[2] = {0, 0};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr,
                         "[glimmer] hybrid CPU+GPU FFN active: %d layers split (%d groups, %.1f MiB RAM, %d CPU workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / (1024.0 * 1024.0), n_workers);
        }

        // 7. Compute compact modulo SWA & draft KV ring capacities (NO power-of-2 4096 rounding!).
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        compute_compact_ring_caps(max_ctx, target_sw_win, max_write_t,
                                  target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            // Draft KV ring needs sliding_window + 32 (2080) to support fixed-T=16 CondLoop tap ingest safely.
            compute_compact_ring_caps(max_ctx, draft_sw_win, 2 * kMaxDraft,
                                      draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        // Classify global vs SWA layers.
        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) {
                global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
            }
        }

        paged_batch_active = (parallel_slots > 1 && model.num_gpus == 1);
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            batch_prefill_chunk = std::min(kMaxChunk, (parallel_slots >= 16) ? 64 : 256);
            batch_swa_cap = (target_sw_win > 0 && target_sw_win + batch_prefill_chunk < max_ctx)
                                ? (target_sw_win + batch_prefill_chunk)
                                : max_ctx;
            max_pages_per_slot = (max_ctx + 63) / 64;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) throw std::runtime_error("strata-glimmer max_k overflow");
        max_k = (max_k + 31) & ~31;

        // 8. Dual-GPU peer access & events.
        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            ev_tap[0].create(0, cudaEventDisableTiming);
            ev_tap[1].create(1, cudaEventDisableTiming);
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            ev_stage_h2d[0].create(0, cudaEventDisableTiming);
            ev_stage_h2d[1].create(1, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_stage_res.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        }

        // 9. Allocate per-device workspaces, 32 MiB double-buffered tile unpack pool, and KV caches.
        const int tail_dev = model.num_gpus - 1;
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        max_logit_rows = std::max(solo_logit_cap, paged_batch_active ? batch_bucket(parallel_slots) : 0);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            w.sm_major = prop.major;
            w.sm_minor = prop.minor;
            w.sm_count = prop.multiProcessorCount;
            w.has_wmma = hip_compat::gcn_has_wmma(prop.gcnArchName);
            const bool is_uma_w = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            w.arch_class = classify_hip_arch(prop.gcnArchName, is_uma_w);
            w.is_uma = (prop.integrated != 0);

            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            w.ev_tok_h2d.create(d, cudaEventDisableTiming);
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
            // Runtime kill-switch: GLIMMER_ROCBLAS_RDNA2=0 disables the HSH path without a rebuild
            // (falls back to the DP4A multi-token / hip_wmma::gemm_f16 prefill). Default ON.
            const bool rb_disabled = (std::getenv("GLIMMER_ROCBLAS_RDNA2") != nullptr &&
                                      std::atoi(std::getenv("GLIMMER_ROCBLAS_RDNA2")) == 0);
            if (!w.has_wmma && !rb_disabled) {
                const rocblas_status rb_st = rocblas_create_handle(&w.rb_handle);
                if (rb_st == rocblas_status_success && w.rb_handle) {
                    rocblas_set_stream(w.rb_handle, w.stream);
                    w.rb_c_f16_elems = 8u * 1024u * 1024u; // 16 MiB FP16 scratch for fast HSH GEMM
                    w.rb_c_f16 = w.alloc<__half>(w.rb_c_f16_elems);
                    std::fprintf(stderr, "[glimmer] rocBLAS HSH FP16 prefill enabled on dev %d (rb_c_f16=%zu elems)\n",
                                 d, w.rb_c_f16_elems);
                    if (const char* tuning_path = std::getenv("GLIMMER_ROCBLAS_TUNING"); tuning_path && *tuning_path) {
                        char rb_ver[128] = {0};
                        std::string arch_name(prop.gcnArchName);
                        if (const auto colon = arch_name.find(':'); colon != std::string::npos) arch_name.resize(colon);
                        std::string tune_err;
                        if (rocblas_get_version_string(rb_ver, sizeof rb_ver) == rocblas_status_success &&
                            w.rb_tuning.load(tuning_path, arch_name, rb_ver, tune_err)) {
                            std::fprintf(stderr, "[glimmer] rocBLAS tuning loaded (%s, %zu rows, %s %s)\n",
                                         tuning_path, w.rb_tuning.rows().size(), arch_name.c_str(), rb_ver);
                        } else {
                            std::fprintf(stderr, "[glimmer] rocBLAS tuning refused (%s): %s\n", tuning_path, tune_err.c_str());
                        }
                    }
                    // Prefill attention tuning tables (optional; empty tables keep the default picks).
                    for (int ai = 0; ai < 2; ++ai) {
                        const char* env_name = ai == 0 ? "GLIMMER_ATTN_ROCBLAS_TUNING"
                                                       : "GLIMMER_ATTN_ROCBLAS_TUNING_F16";
                        const char* attn_path = std::getenv(env_name);
                        if (!attn_path || !*attn_path) continue;
                        std::string arch_name(prop.gcnArchName);
                        if (const auto colon = arch_name.find(':'); colon != std::string::npos) arch_name.resize(colon);
                        std::string attn_err;
                        char attn_ver[128] = {0};
                        auto& attn_table = ai == 0 ? w.rb_attn_tuning : w.rb_attn_tuning_f16;
                        if (rocblas_get_version_string(attn_ver, sizeof attn_ver) == rocblas_status_success &&
                            attn_table.load(attn_path, arch_name, attn_ver, attn_err)) {
                            std::fprintf(stderr, "[glimmer] attention tuning loaded (%s, %zu rows, %s %s)\n",
                                         attn_path, attn_table.rows().size(), arch_name.c_str(), attn_ver);
                        } else {
                            std::fprintf(stderr, "[glimmer] attention tuning refused (%s): %s\n", attn_path, attn_err.c_str());
                        }
                    }
                } else {
                    std::fprintf(stderr, "[glimmer] rocBLAS handle creation failed on dev %d (status=%d); DP4A prefill fallback\n",
                                 d, int(rb_st));
                    w.rb_handle = nullptr;
                }
            } else if (rb_disabled) {
                std::fprintf(stderr, "[glimmer] rocBLAS HSH prefill disabled by GLIMMER_ROCBLAS_RDNA2=0; DP4A prefill fallback\n");
            }
#endif
            // Cleanroom AMD HIP backend uses native Wave32 WMMA + tiled dense GEMMs (0 rocBLAS/hipBLAS/hipBLASLt!).


            // Dynamic tile dequantization pool (32 MiB baseline; 128 MiB on >= 20 GiB RDNA3/4 GPUs for 4x fewer prefill tile launches)
            const size_t hip_default_tile_pool =
                (!w.is_uma && prop.totalGlobalMem >= (19ull << 30))
                    ? (128ull << 20)
                    : (2ull * DeviceWorkspace::kTileDeqPanelBytes);
            w.tile_deq_pool_bytes = std::max<size_t>(
                hip_default_tile_pool,
                static_cast<size_t>(plan.tile_deq_pool_bytes));
            w.tile_deq_panel_bytes = w.tile_deq_pool_bytes / 2u;
            w.tile_deq_buf = w.alloc<uint8_t>(w.tile_deq_pool_bytes);
            w.d_amax_u32   = w.alloc<uint32_t>(1);
            w.d_act_scale  = w.alloc<float>(1);
            if (d == 0) {
                w.d_tok_ids = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
            }

            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            // Lifetime-aliased activation arenas (Arena A: Q/K/V/gate/attn_out & FFN gate/act; Arena B: branch & FFN up)
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;
            w.attn_tail = w.attn_out + static_cast<size_t>(kMaxChunk) * q_dim;
            w.attn_tail_floats = arena_a_floats - static_cast<size_t>(kMaxChunk) * (3u * q_dim + 2048u);
            w.arena_b_floats = arena_b_floats;
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
            if (w.rb_handle != nullptr && cfg.n_kv > 0) {
                // FP16 packed-query buffer for opt-in FP16 prefill attention: [kMaxChunk * group][head_dim].
                w.gemm_attn_qp16 = w.alloc<__half>(static_cast<size_t>(kMaxChunk) *
                                                   static_cast<size_t>(cfg.n_head / cfg.n_kv) *
                                                   static_cast<size_t>(cfg.head_dim));
            }
#endif

            if (model.num_gpus == 2 && d != model.draft_device && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            }

            // Shared activation quant buffer (Q8_1 / FP16 / BF16)
            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const size_t act_scratch = std::max<size_t>(
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(__half));
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            w.q8_1  = shared_act;
            w.x_f16 = reinterpret_cast<__half*>(shared_act);
            w.ffn_q8_1 = w.alloc<uint8_t>(3u * ((static_cast<size_t>(I) + 31u) / 32u) * 36u);

            // Hybrid CPU+GPU FFN per-device double-buffered copy streams & private d_y_cpu[2]
            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_out_stream, cudaStreamNonBlocking));
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_in_stream, cudaStreamNonBlocking));
                w.ev_x_ready.create(d, cudaEventDisableTiming);
                w.ev_d2h_done.create(d, cudaEventDisableTiming);
                w.ev_h2d_done.create(d, cudaEventDisableTiming);
                for (int s = 0; s < 2; ++s) {
                    w.ev_h2d_slot_done[s].create(d, cudaEventDisableTiming);
                    w.ev_cpu_y_consumed[s].create(d, cudaEventDisableTiming);
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV + TC16 Split-K scratch
            if (use_kv_split && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.n_head) *
                                    static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                w.kv_part_o_floats = n_ml * static_cast<size_t>(cfg.head_dim);
                w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
            }

            // Logits, argmax, topk16, and DFlash-2 scratch
            const bool is_tail  = (d == model.num_gpus - 1);
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            if (is_tail || is_draft) {
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size));
                const size_t topk_elems = std::max<size_t>(
                    15u * 16u * 16u,
                    static_cast<size_t>(max_arg_rows) * 32u);
                w.topk_part = w.alloc<kernels::DraftCand>(topk_elems);
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                if (model.df_cfg.enabled && !is_draft) {
                    w.df_cands  = w.alloc<kernels::DraftCand>(15u * 16u);
                    w.df_cand_q = w.alloc<float>(15u * 16u);
                    w.df_ids    = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                    w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                }
            }
            if (is_draft) {
                w.topk_part_cnt = w.alloc<uint8_t>(15u * 16u);
                const auto& dc = model.df_cfg;
                w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch; // aliases Arena B
                w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(15u * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<kernels::DraftCand>(15u * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(15u);
                w.df_cand_q = w.alloc<float>(15u * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(1);
                w.df_d_kv_len = w.alloc<int>(1);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                         static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                }
            }

            if (d == 0) vram_note("after workspace");
            // Allocate KV caches: either Paged Multi-Request pools (parallel_slots > 1) or Solo pools (C1).
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t swa_row_bytes    = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);

            if (paged_batch_active) {
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_row_bytes;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) {
                        w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                        w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    }
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) *
                                                   static_cast<size_t>(max_pages_per_slot));
                GLIMMER_CUDA_CHECK(cudaMemset(
                    w.d_page_tables, 0xFF,
                    static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
                w.d_slot_ids         = w.alloc<int32_t>(64);
                w.d_slot_pos         = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax     = w.alloc<int32_t>(64);

                // Size global physical page pool to fill remaining safe VRAM cleanly
                // (preserving BitplaneHead + 1.5 GiB headroom when planner enabled it and min shared KV fits).
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                const uint64_t bytes_per_page_all =
                    static_cast<uint64_t>(std::max(1, n_global_layers)) * 2ull * 64ull *
                    static_cast<uint64_t>(global_row_bytes);
                uint64_t reserve_b = std::min<uint64_t>(
                    plan.vram_safety_reserve_bytes,
                    (free_b > 256ull * kMiB) ? (free_b - 256ull * kMiB) : 0ull);
                
                const uint64_t avail_for_pages = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
                const int64_t max_needed_pages =
                    static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
                const int64_t avail_pages = static_cast<int64_t>(avail_for_pages / bytes_per_page_all);
                total_phys_pages = std::min(max_needed_pages, avail_pages);
                if (total_phys_pages < parallel_slots) {
                    throw std::runtime_error(
                        "Insufficient free VRAM for paged global KV pool (need at least " +
                        std::to_string(parallel_slots) + " pages, available " +
                        std::to_string(avail_pages) + "; try --kv nvfp4 or --kv q4_1 or --kv-swa q8_0)");
                }
                kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot, 64);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
                const size_t pool_layer_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_row_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                    w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                }
                tiered_kv.configure(
                    static_cast<uint64_t>(total_phys_pages) * bytes_per_page_all,
                    plan.global_kv_ram_tier1_bytes,
                    plan.global_kv_ssd_tier2_bytes,
                    opts.kv_spill_dir.empty() ? std::string() : (opts.kv_spill_dir + "/glimmer_kv_manifest.bin"));
            } else {
                w.cache_k.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_k8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));

                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    const bool is_full = (cfg.sw_pattern[l] == 0);
                    const KvMode lkv = is_full ? global_kv_mode : swa_kv_mode;
                    const size_t rb = is_full ? global_row_bytes : swa_row_bytes;
                    const int cap = is_full ? max_ctx : target_swa_alloc_cap;
                    const size_t total_bytes = static_cast<size_t>(cap) * rb;
                    if (elastic && is_full) {
                        const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * rb;
                        const bool vmm_ok = strata::nemochonk::nc_vmm_granularity(d) > 0;
                        const bool ok = vmm_ok
                            ? (w.vmm_k[l].init(d, total_bytes, init_bytes) &&
                               w.vmm_v[l].init(d, total_bytes, init_bytes))
                            : (w.vmm_k[l].init_copy(d, total_bytes, init_bytes) &&
                               w.vmm_v[l].init_copy(d, total_bytes, init_bytes));
                        if (!ok) {
                            throw std::runtime_error("HIP elastic KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        if (!vmm_ok) elastic_copy = true;
                        w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                        void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                        void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (lkv == KvMode::Fp16) {
                        const size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(cfg.n_kv) *
                                             static_cast<size_t>(cfg.head_dim);
                        w.cache_k[l] = w.alloc<__half>(elems);
                        w.cache_v[l] = w.alloc<__half>(elems);
                    } else {
                        w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                        w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                    }
                }
                if (elastic) {
                    kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);
                    if (elastic_copy) {
                        std::fprintf(stderr,
                                     "[glimmer] elastic global KV on device %d: no HIP VMM, growing by copy "
                                     "(%d of %d tokens allocated now)\n", d, kv_mapped_tokens, max_ctx);
                    }
                }
            }
        }

        vram_note("after KV");
        // 10. Host pinned I/O buffers & zero-copy host-mapped embedding registration.
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_tok_ids.alloc(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
        h_out_ids.alloc(static_cast<size_t>(std::max(kMaxSoloVerify, 64)));
        h_out_acc.alloc(static_cast<size_t>(kMaxSoloVerify));
        {
            const int emb_qt = model.tok_embd.qtype;
            const bool emb_qt_ok = (emb_qt == 0 || emb_qt == 1 || emb_qt == 8 || emb_qt == 30) &&
                                   (emb_qt != 8 || (cfg.n_embd >= 32 && (cfg.n_embd & 31) == 0));
            if (emb_qt_ok && !model.tok_embd.data.empty()) {
                int can_map = 0;
                if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && can_map) {
                    void* host_ptr = const_cast<uint8_t*>(model.tok_embd.data.data());
                    const size_t host_bytes = model.tok_embd.data.size();
                    cudaError_t reg_err = cudaHostRegister(
                        host_ptr, host_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                    if (reg_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        reg_err = cudaHostRegister(host_ptr, host_bytes, cudaHostRegisterMapped);
                    }
                    if (reg_err == cudaSuccess) {
                        void* dev_ptr = nullptr;
                        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr != nullptr) {
                            d_emb_table = dev_ptr;
                            emb_table_registered = true;
                        } else {
                            (void)cudaGetLastError();
                            (void)cudaHostUnregister(host_ptr);
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (paged_batch_active) {
            h_slot_ids.alloc(64);
            h_slot_pos.alloc(64);
            h_batch_tokens.alloc(64);
            h_prefill_slot_ids.resize(static_cast<size_t>(kMaxChunk));
            h_prefill_slot_pos.resize(static_cast<size_t>(kMaxChunk));
        }
        if (model.df_cfg.enabled) {
            h_df_anchor.alloc(1);
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        h_ids.resize(static_cast<size_t>(kMaxSoloVerify));
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
        }

        // Enable PDL (Programmatic Dependent Launch) on Hopper / Blackwell (sm_90+).
        {
            bool all_sm90 = true;
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].sm_major < 9) all_sm90 = false;
            }
            strata::glimmer::pdl::set_enabled(all_sm90);
        }

        vram_note("after host buffers");
        // Copy-growth elastic KV has to be able to reach max_ctx later.  The repacked weights give their
        // extra bytes back on demand (evict_repacked_for_vram), so what must fit now, before the repack,
        // is the rest of the global KV plus a floor.  When it does not fit, allocate all of it now: that
        // is the static pool, and it fails here at start instead of in the middle of a conversation.
        if (elastic_copy && !paged_batch_active && kv_mapped_tokens < max_ctx) {
            const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            bool fits = true;
            for (int d = 0; d < model.num_gpus && fits; ++d) {
                size_t rest = 0;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0 || model.layers[l].device != d) continue;
                    rest += 2u * static_cast<size_t>(max_ctx - kv_mapped_tokens) * rb;
                }
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    fits = false;
                } else if (free_b < rest + (768ull << 20)) {
                    fits = false;
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (!fits) {
                std::fprintf(stderr, "[glimmer] elastic global KV: the full %d-token KV does not fit beside a "
                                     "reserve, allocating all of it now (static pool)\n", max_ctx);
                ensure_kv_mapped(max_ctx);
                kv_static_fallback = true;
            }
        }

        // 10b. Priority-ordered lossless VRAM-headroom IQ* -> fast zero-LUT block repacking (< 0.2s on GPU, 0 quality loss).
        target_gguf_path = opts.target_gguf;
        repack_iq_weights_on_gpu();

        vram_note("after IQ repack");
        // 11. Populate EngineRuntimeInfo diagnostic summary.
        rt_info.arch_class = glimmer_arch_name(plan.arch);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
        rt_info.draft_ring_cap = draft_kv_ring_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.df_cfg.enabled && model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = use_fp8_prefill;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.host_ffn_bytes = host_ffn_bytes;
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        std::fprintf(stderr,
                     "[glimmer] ready: arch=%s kv_global=%s kv_swa=%s ctx=%d parallel=%d chunk=%d swa_ring=%d "
                     "draft=%d(host_sel=%d,ring=%d) suffix=%d fp8_pf=%d nvfp4_pf=%d tile_mib=%zu bp_head=%d gpu_emb=%d cpu_ffn=%d/%d paged_pages=%lld\n",
                     rt_info.arch_class.c_str(), rt_info.global_kv_name.c_str(), rt_info.swa_kv_name.c_str(),
                     rt_info.max_context, rt_info.batch_slots, kMaxChunk, rt_info.swa_ring_cap,
                     rt_info.dflash_loaded ? 1 : 0, rt_info.host_selector_active ? 1 : 0,
                     rt_info.draft_ring_cap, rt_info.suffix_enabled ? 1 : 0,
                     rt_info.fp8_prefill_active ? 1 : 0, use_nvfp4_prefill ? 1 : 0,
                     ws[0].tile_deq_pool_bytes / (1024u * 1024u), use_bitplane_head ? 1 : 0,
                     can_gpu_embed() ? 1 : 0, rt_info.cpu_ffn_layers_split,
                     rt_info.total_cpu_ffn_groups, static_cast<long long>(total_phys_pages));
        if (swa_ckpt_usable()) {
            std::fprintf(stderr, "[glimmer] sliding-window checkpoints: every %d tokens (every %d up to %d) and "
                                 "at each prompt end, up to %d in RAM (%.0f MiB each)\n",
                         swa_ckpt_every, std::min(swa_ckpt_every, kSwaCkptDenseEvery), kSwaCkptDenseUntil,
                         swa_ckpt_max, static_cast<double>(swa_ckpt_bytes(target_sw_win)) / (1024.0 * 1024.0));
        }
    }

    void destroy_captured_graphs() {
        cudaSetDevice(0);
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
        }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
        }
        cudaSetDevice(0);
    }

    // The ROCm runtime rounds every device allocation above 1 MiB up to a multiple of 2 MiB (measured on
    // gfx1030 / ROCm 7.2.4: ~1 MiB lost per tensor on average).  Weight tensors that are never swapped
    // (no IQ repack target) move into shared slabs here, right after the load and before anything keeps a
    // weight pointer.  The slabs are owned by the engine; the moved matrices become views into them.
    std::vector<void*> weight_slabs;

    void consolidate_static_weights() {
        const char* env = std::getenv("GLIMMER_WEIGHT_SLABS");
        if (env && env[0] == '0') return;
        if (model.num_gpus != 1) return;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (prop.integrated != 0) return; // UMA: no dedicated VRAM to win back

        constexpr size_t kRound = 2ull << 20;      // runtime granularity above 1 MiB
        constexpr size_t kMinBytes = 1ull << 20;   // smaller allocations use the runtime's 4 KiB fragment allocator
        constexpr size_t kMaxBytes = 160ull << 20;
        constexpr size_t kSlabBytes = 256ull << 20;
        constexpr size_t kAlign = 4096;
        constexpr size_t kTransientFloor = 512ull << 20;
        auto round_up = [](size_t v, size_t a) { return (v + a - 1u) / a * a; };

        std::vector<GpuMatrix*> all;
        auto add = [&](GpuMatrix& m) {
            if (m.d_ptr && m.bytes > 0 && m.device == 0) all.push_back(&m);
        };
        for (auto& lw : model.layers) {
            add(lw.wq); add(lw.wk); add(lw.wv); add(lw.wkv); add(lw.wgate); add(lw.wo);
            add(lw.wffn_gate); add(lw.wffn_up); add(lw.wffn_down);
        }
        add(model.output_weight); add(model.output_weight_draft);
        add(model.df_fc); add(model.df_sel_hidden); add(model.df_sel_pred); add(model.df_sel_succ);
        for (auto& dl : model.df_layers) {
            add(dl.wq); add(dl.wk); add(dl.wv); add(dl.wo);
            add(dl.wffn_gate); add(dl.wffn_up); add(dl.wffn_down);
            add(dl.attn_conv_proj); add(dl.ffn_conv_proj);
        }

        std::vector<GpuMatrix*> movable;
        for (GpuMatrix* m : all) {
            if (!m->owns_mem || m->bytes <= kMinBytes || m->bytes > kMaxBytes) continue;
            if (glimmer_repack_target_qtype(m->qtype) != 0) continue; // swapped by the IQ repack / eviction
            if (m->d_nvfp4_fp4 || m->d_nvfp4_sf || m->d_repack) continue;
            bool dup = false;
            for (const GpuMatrix* o : movable) dup = dup || (o->d_ptr == m->d_ptr);
            if (!dup) movable.push_back(m);
        }
        if (movable.size() < 2) return;

        struct Moved { const uint8_t* old_ptr; size_t bytes; uint8_t* new_ptr; };
        std::vector<Moved> moved;
        std::vector<const GpuMatrix*> moved_mats;
        size_t rounded_before = 0, rounded_after = 0;

        size_t i = 0;
        while (i < movable.size()) {
            size_t j = i, slab_bytes = 0;
            while (j < movable.size()) {
                const size_t nb = round_up(movable[j]->bytes, kAlign);
                if (j > i && slab_bytes + nb > kSlabBytes) break;
                slab_bytes += nb;
                ++j;
            }
            if (j - i < 2) break; // a slab with one tensor saves nothing
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < slab_bytes + kTransientFloor) {
                (void)cudaGetLastError();
                break;
            }
            void* slab = nullptr;
            if (cudaMalloc(&slab, slab_bytes) != cudaSuccess || !slab) {
                (void)cudaGetLastError();
                break;
            }
            weight_slabs.push_back(slab);
            model.vram_bytes[0] += slab_bytes;
            rounded_after += round_up(slab_bytes, kRound);
            size_t off = 0;
            for (size_t k = i; k < j; ++k) {
                GpuMatrix* m = movable[k];
                uint8_t* dst = static_cast<uint8_t*>(slab) + off;
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst, m->d_ptr, m->bytes, cudaMemcpyDeviceToDevice));
                moved.push_back(Moved{static_cast<const uint8_t*>(m->d_ptr), m->bytes, dst});
                moved_mats.push_back(m);
                rounded_before += round_up(m->bytes, kRound);
                model.replace_gpu_alloc(0, m->d_ptr, nullptr, m->bytes, 0u); // frees the old tensor
                m->d_ptr = dst;
                m->owns_mem = false;
                off += round_up(m->bytes, kAlign);
            }
            i = j;
        }
        if (moved.empty()) return;

        // Re-point views into moved tensors (stacked wk/wv, draft LM head alias).
        for (GpuMatrix* m : all) {
            if (std::find(moved_mats.begin(), moved_mats.end(), m) != moved_mats.end()) continue;
            const uint8_t* p = static_cast<const uint8_t*>(m->d_ptr);
            for (const Moved& mv : moved) {
                if (p >= mv.old_ptr && p < mv.old_ptr + mv.bytes) {
                    m->d_ptr = mv.new_ptr + (p - mv.old_ptr);
                    break;
                }
            }
        }
        std::fprintf(stderr, "[glimmer] weight slabs: %zu static tensors in %zu slabs (%.1f MiB of 2 MiB "
                             "allocation rounding won back)\n",
                     moved.size(), weight_slabs.size(),
                     (static_cast<double>(rounded_before) - static_cast<double>(rounded_after)) / (1024.0 * 1024.0));
    }

    static int iq_repack_qtype_prio(int qt) noexcept {
        switch (qt) {
            case 29: return 70; // IQ1_M (slowest -> 2.3x gain)
            case 16: return 60; // IQ2_XXS
            case 19: return 55; // IQ1_S
            case 17: return 45; // IQ2_XS
            case 18: return 40; // IQ3_XXS
            case 22: return 30; // IQ2_S
            case 21: return 20; // IQ3_S
            default: return 0;
        }
    }

    // RDNA2 has no WMMA path, so every decode projection is a DP4A GEMV and VRAM is what limits the repack.
    // Order by time saved per extra byte instead (measured on gfx1030 at verify width 5: native GB/s
    // IQ1_M 50, IQ1_S 58, IQ2_XS 97, IQ2_XXS 99, IQ2_S 108, IQ3_XXS 131, IQ3_S 141; repacked 300-400).
    static int iq_repack_qtype_prio_rdna2(int qt) noexcept {
        switch (qt) {
            case 29: return 70; // IQ1_M
            case 19: return 60; // IQ1_S
            case 22: return 50; // IQ2_S
            case 21: return 45; // IQ3_S
            case 17: return 40; // IQ2_XS
            case 18: return 30; // IQ3_XXS
            case 16: return 20; // IQ2_XXS
            default: return 0;
        }
    }

    void repack_iq_weights_on_gpu() {
        const char* env_off = std::getenv("GLIMMER_IQ_REPACK");
        if (env_off && env_off[0] == '0') return;

        struct Cand {
            GpuMatrix* mat = nullptr;
            std::string name;
            int device = 0;
            int dst_qt = 0;
            size_t new_bytes = 0;
            size_t delta_bytes = 0;
            int priority = 0;
        };
        std::vector<Cand> cands;
        // Same repacked format per source type for FFN and attention, so on RDNA2 the tensor category
        // does not change the gain per byte: keep only a small bias so that ties go to the FFN.
        const bool rdna2_order = (model.num_gpus == 1 && !ws[0].has_wmma && !ws[0].is_uma);
        auto consider = [&](GpuMatrix& m, const std::string& name, int cat_prio) {
            if (!m.d_ptr || !m.owns_mem || m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 255) != 0) return;
            const int dst_qt = glimmer_repack_target_qtype(m.qtype);
            if (dst_qt == 0) return;
            const size_t rb = glimmer_repack_row_bytes(dst_qt, m.n_in);
            if (rb == 0) return;
            const size_t nb = rb * static_cast<size_t>(m.n_out);
            const size_t delta = (nb > m.bytes) ? (nb - m.bytes) : 0u;
            const int prio = rdna2_order ? (iq_repack_qtype_prio_rdna2(m.qtype) * 10 + cat_prio / 200)
                                         : (cat_prio + iq_repack_qtype_prio(m.qtype));
            cands.push_back(Cand{&m, name, m.device, dst_qt, nb, delta, prio});
        };

        for (int l = 0; l < model.cfg.n_layers; ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!lw.host_ffn.active()) {
                consider(lw.wffn_gate, p + "ffn_gate.weight", 1000);
                consider(lw.wffn_up,   p + "ffn_up.weight",   1000);
                consider(lw.wffn_down, p + "ffn_down.weight", 1000);
            }
            consider(lw.wq,    p + "attn_q.weight",      200);
            consider(lw.wgate, p + "attn_gate.weight",   200);
            consider(lw.wo,    p + "attn_output.weight", 200);
        }
        consider(model.output_weight, "output.weight", 100);

        if (cands.empty()) return;

        // Sort highest priority first (FFN before attention, slowest IQ* first).
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.priority > b.priority;
        });

        const double t0 = now_sec();
        int total_repacked = 0;
        size_t total_delta_bytes = 0;
        size_t free_after_min = 0;

        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            // With a copy-growth elastic KV nothing else allocates after start-up (checked with an
            // allocation trace), and KV growth takes repacked weights back when it needs the room
            // (evict_repacked_for_vram keeps 512 MiB free), so the reserve only has to cover that floor
            // plus the first growth steps.  GLIMMER_IQ_REPACK_RESERVE_MIB overrides it.
            size_t reserve = ws[d].is_uma
                ? std::max<size_t>(4ull << 30, total_b / 8u)
                : (elastic_copy ? (640ull << 20) : std::max<size_t>(768ull << 20, total_b / 16u));
            if (const char* env_res = std::getenv("GLIMMER_IQ_REPACK_RESERVE_MIB")) {
                const long long mib = std::atoll(env_res);
                if (mib >= 0) reserve = static_cast<size_t>(mib) << 20;
            }
            size_t budget = (free_b > reserve) ? (free_b - reserve) : 0u;

            for (auto& c : cands) {
                if (c.device != d) continue;
                // Need transient headroom for new_bytes before freeing old buffer, and net delta within budget.
                if (c.delta_bytes > budget) continue;
                size_t cur_free = 0, cur_tot = 0;
                if (cudaMemGetInfo(&cur_free, &cur_tot) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                const size_t transient_floor = ws[d].is_uma ? (2ull << 30) : (256ull << 20);
                if (cur_free < c.new_bytes + transient_floor) continue;

                void* dst_ptr = nullptr;
                const cudaError_t merr = cudaMalloc(&dst_ptr, c.new_bytes);
                if (merr != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                if (!glimmer_repack_iq_gpu(c.mat->qtype, c.mat->d_ptr, c.dst_qt, dst_ptr,
                                           c.mat->n_in, c.mat->n_out, ws[d].stream)) {
                    (void)cudaGetLastError();
                    cudaFree(dst_ptr);
                    continue;
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));

                void* old_ptr = c.mat->d_ptr;
                const int old_qt = c.mat->qtype;
                const size_t old_bytes = c.mat->bytes;
                model.replace_gpu_alloc(d, old_ptr, dst_ptr, old_bytes, c.new_bytes);
                c.mat->d_ptr = dst_ptr;
                c.mat->qtype = c.dst_qt;
                c.mat->bytes = c.new_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = dst_ptr;
                    model.output_weight_draft.qtype = c.dst_qt;
                    model.output_weight_draft.bytes = c.new_bytes;
                }

                budget = (budget >= c.delta_bytes) ? (budget - c.delta_bytes) : 0u;
                total_delta_bytes += c.delta_bytes;
                ++total_repacked;
                repacked_entries.push_back(RepackEntry{
                    c.mat, c.name, d, old_qt, c.dst_qt, old_bytes, c.new_bytes, c.priority});
            }
            size_t f_end = 0, t_end = 0;
            if (cudaMemGetInfo(&f_end, &t_end) == cudaSuccess) {
                free_after_min = (d == 0) ? f_end : std::min(free_after_min, f_end);
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        // A later pass (maybe_shrink_kv) only sees the matrices that are still in their native layout.
        iq_repack_candidates = cands.size() + repacked_entries.size() - static_cast<size_t>(total_repacked);
        update_rdna2_rocblas_min_t();
        const double dt = now_sec() - t0;
        std::fprintf(stderr,
                     "[glimmer] iq_repack: repacked=%d/%zu mats (+%.2fGiB, %.3fs, free=%.2fGiB)\n",
                     total_repacked, cands.size(),
                     static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0 * 1024.0),
                     dt,
                     static_cast<double>(free_after_min) / (1024.0 * 1024.0 * 1024.0));
    }

    size_t evict_repacked_for_vram(int dev, size_t need_bytes) {
        if (repacked_entries.empty() || target_gguf_path.empty()) return 0u;
        size_t freed = 0u;
        int evicted = 0;
        try {
            auto gm = GgufReader::open(target_gguf_path);
            GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dev].stream));
            std::vector<uint8_t> raw;
            // Evict lowest-priority entries first (from back of priority-sorted vector).
            for (auto it = repacked_entries.end(); it != repacked_entries.begin() && freed < need_bytes; ) {
                --it;
                if (it->device != dev) continue;
                size_t shard_idx = 0;
                const GgufTensorInfo* ti = gm.find_tensor(it->tensor_name, &shard_idx);
                if (!ti) continue;
                raw.resize(it->orig_bytes);
                gm.read_tensor_slice(shard_idx, *ti, 0, raw.data(), it->orig_bytes);

                void* compact_ptr = nullptr;
                if (cudaMalloc(&compact_ptr, it->orig_bytes) != cudaSuccess || !compact_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(compact_ptr, raw.data(), it->orig_bytes, cudaMemcpyHostToDevice));
                void* old_ptr = it->mat->d_ptr;
                model.replace_gpu_alloc(dev, old_ptr, compact_ptr, it->repacked_bytes, it->orig_bytes);
                it->mat->d_ptr = compact_ptr;
                it->mat->qtype = it->orig_qtype;
                it->mat->bytes = it->orig_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = compact_ptr;
                    model.output_weight_draft.qtype = it->orig_qtype;
                    model.output_weight_draft.bytes = it->orig_bytes;
                }
                if (it->repacked_bytes > it->orig_bytes) freed += (it->repacked_bytes - it->orig_bytes);
                ++evicted;
                it = repacked_entries.erase(it);
            }
        } catch (...) {
            // Best-effort eviction; do not mask caller errors.
        }
        if (evicted > 0) {
            destroy_captured_graphs();
            update_rdna2_rocblas_min_t();
            rt_info.vram_bytes[dev] = model.vram_bytes[dev] + ws[dev].alloc_bytes;
            std::fprintf(stderr, "[glimmer] iq_repack: evicted %d mats on dev %d (freed %.1fMiB for KV)\n",
                         evicted, dev, static_cast<double>(freed) / (1024.0 * 1024.0));
        }
        return freed;
    }

    // Handed-range loan: evicted tensors keep their allocations. The
    // engine records the blocks and hands them to the miner (see
    // IDLE_START), which carves buffers from them; restore re-uploads
    // into the same pointers, so restore can never OOM or fragment.
    // Requires num_gpus == 1 and weight slabs disabled
    // (GLIMMER_WEIGHT_SLABS=0); with slabs on, tensors are non-owning
    // views into shared allocations and cannot be handed out singly.
    // The library never sees a pointer into engine memory it may
    // retain after a pause: ranges are re-adopted on every start.
    bool evict_weights_for_loan(size_t need_bytes, size_t* freed_out,
                                std::vector<std::pair<uint64_t, uint64_t>>* ranges_out,
                                std::string* err) {
        if (loan_active_) { if (err) *err = "idle loan already active"; return false; }
        if (model.num_gpus != 1) { if (err) *err = "idle loan requires --gpus 1"; return false; }
        if (!weight_slabs.empty()) {
            if (err) *err = "idle loan requires GLIMMER_WEIGHT_SLABS=0 (slab views cannot be handed out individually)";
            return false;
        }
        if (target_gguf_path.empty()) { if (err) *err = "no GGUF path for re-upload"; return false; }
        // Candidates: attention/head tensors first (smaller, read every
        // step but cheap to re-upload), FFN last. Never a repacked
        // tensor, never a view into a shared allocation (wk/wv into
        // wkv, output_weight_draft alias), never a tensor with a
        // repack shadow or NVFP4 prepack.
        struct Cand { GpuMatrix* mat; std::string name; int prio; };
        std::vector<Cand> cands;
        auto add = [&](GpuMatrix* m, const std::string& name, int prio) {
            if (!m || !m->d_ptr || !m->owns_mem) return;
            if (m->device != 0 || m->bytes == 0) return;
            // Repacked tensors: m->qtype/m->bytes are the repacked
            // layout, not the GGUF payload, so they cannot be
            // restored by a plain GGUF re-upload. Excluded via the
            // registry (the reliable signal), not the qtype test.
            for (const auto& e : repacked_entries) if (e.mat == m) return;
            if (m->d_nvfp4_fp4 || m->d_nvfp4_sf || m->d_repack) return;
            cands.push_back(Cand{m, name, prio});
        };
        for (size_t l = 0; l < model.layers.size(); ++l) {
            auto& lw = model.layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            add(&lw.wq, p + "attn_q.weight", 0);
            add(&lw.wk, p + "attn_k.weight", 0);
            add(&lw.wv, p + "attn_v.weight", 0);
            add(&lw.wgate, p + "attn_gate.weight", 0);
            add(&lw.wo, p + "attn_output.weight", 0);
            add(&lw.wffn_gate, p + "ffn_gate.weight", 1);
            add(&lw.wffn_up, p + "ffn_up.weight", 1);
            add(&lw.wffn_down, p + "ffn_down.weight", 1);
        }
        add(&model.output_weight, "output.weight", 0);
        // Note: output_weight_draft may alias output_weight (when
        // draft_device == tail_dev); restoring output_weight must
        // re-point the alias, which restore_idle_loan handles.
        std::stable_sort(cands.begin(), cands.end(),
                         [](const Cand& a, const Cand& b) { return a.prio < b.prio; });
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        if (ws[0].copy_out_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].copy_out_stream));
        if (ws[0].copy_in_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].copy_in_stream));
        size_t freed = 0;
        try {
            for (const auto& c : cands) {
                if (freed >= need_bytes) break;
                // Do not overshoot the target: restore needs the evicted
                // total plus per-allocation rounding, and the slack over
                // the evicted total is what keeps the last tensors from
                // OOMing after a mining session.
                if (freed + c.mat->bytes > need_bytes && freed > 0) break;
                LoanedTensor lt;
                lt.mat = c.mat;
                lt.tensor_name = c.name;
                lt.device = 0;
                lt.bytes = c.mat->bytes;
                lt.old_ptr = c.mat->d_ptr;
                // Hand the block to the miner (kept allocated; restore
                // re-uploads into it). The tensor is logically evicted:
                // compute must not use it while the loan is active.
                c.mat->d_ptr = nullptr;
                loaned_.push_back(lt);
                if (ranges_out) ranges_out->push_back({reinterpret_cast<uint64_t>(lt.old_ptr), lt.bytes});
                freed += lt.bytes;
            }
        } catch (...) {
            // Roll back: re-upload what was already evicted so the
            // engine is never left with dangling weights.
            restore_idle_loan();
            if (err) *err = "idle loan eviction failed; rolled back";
            return false;
        }
        if (freed == 0) { if (err) *err = "no evictable tensors"; return false; }
        destroy_captured_graphs();
        update_rdna2_rocblas_min_t();
        rt_info.vram_bytes[0] = model.vram_bytes[0] + ws[0].alloc_bytes;
        loan_active_ = true;
        if (freed_out) *freed_out = freed;
        if (ranges_out) std::fprintf(stderr, "[glimmer] idle loan: handed %zu tensors (%.1f MiB) to miner\n",
                                     loaned_.size(), static_cast<double>(freed) / (1024.0 * 1024.0));
        return true;
    }

    // Re-upload every evicted tensor from the GGUF. Returns false if
    // any tensor could not be restored (the caller must not run
    // compute in that case). Restored tensors are dropped from the
    // pending list; un-restored ones stay, so a later pause can
    // retry them instead of leaving the engine with NULL pointers.
    bool restore_idle_loan(std::string* err = nullptr) {
        if (!loan_active_ || loaned_.empty()) { loan_active_ = false; return true; }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        if (ws[0].copy_out_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].copy_out_stream));
        if (ws[0].copy_in_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].copy_in_stream));
        std::vector<LoanedTensor> pending;
        bool ok = true;
        {
            size_t f0 = 0, t0 = 0;
            if (cudaMemGetInfo(&f0, &t0) == cudaSuccess) {
                std::fprintf(stderr, "[glimmer] idle loan: restore entry free=%.1f MiB of %.1f MiB (%zu tensors)\n",
                             static_cast<double>(f0) / (1024.0 * 1024.0), static_cast<double>(t0) / (1024.0 * 1024.0),
                             loaned_.size());
            }
        }
        // Restore in eviction order (attention first, then FFN): the
        // configuration with the fewest failures observed (3 tensors
        // vs 16 for largest-first). Pending tensors survive for retry.
        const std::vector<LoanedTensor>& order = loaned_;
        try {
            auto gm = GgufReader::open(target_gguf_path);
            std::vector<uint8_t> raw;
            for (auto& lt : order) {
                bool restored = false;
                try {
                    size_t shard_idx = 0;
                    const GgufTensorInfo* ti = gm.find_tensor(lt.tensor_name, &shard_idx);
                    if (!ti) {
                        std::fprintf(stderr, "[glimmer] idle loan: tensor %s not found in GGUF\n", lt.tensor_name.c_str());
                    } else {
                        const size_t payload = tensor_payload_bytes(ti->qtype, ti->dims);
                        if (payload != lt.bytes) {
                            std::fprintf(stderr, "[glimmer] idle loan: %s payload %zu != recorded %zu (qtype %d)\n",
                                         lt.tensor_name.c_str(), payload, lt.bytes, ti->qtype);
                        } else {
                            raw.resize(lt.bytes);
                            gm.read_tensor_slice(shard_idx, *ti, 0, raw.data(), lt.bytes);
                            // Handed-range loan: the block was never freed,
                            // so restore is a plain re-upload into the
                            // original pointer. No allocation, no OOM.
                            GLIMMER_CUDA_CHECK(cudaMemcpy(lt.old_ptr, raw.data(), lt.bytes, cudaMemcpyHostToDevice));
                            lt.mat->d_ptr = lt.old_ptr;
                            restored = true;
                        }
                    }
                } catch (const std::exception& e) {
                    size_t f1 = 0, t1 = 0;
                    if (cudaMemGetInfo(&f1, &t1) == cudaSuccess) {
                        std::fprintf(stderr, "[glimmer] idle loan: restore of %s failed: %s (free=%.1f MiB, need %zu)\n",
                                     lt.tensor_name.c_str(), e.what(),
                                     static_cast<double>(f1) / (1024.0 * 1024.0), lt.bytes);
                    } else {
                        std::fprintf(stderr, "[glimmer] idle loan: restore of %s failed: %s\n",
                                     lt.tensor_name.c_str(), e.what());
                    }
                } catch (...) {
                    std::fprintf(stderr, "[glimmer] idle loan: restore of %s failed (unknown error)\n",
                                 lt.tensor_name.c_str());
                }
                if (!restored) { ok = false; pending.push_back(lt); }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[glimmer] idle loan: restore exception: %s\n", e.what());
            ok = false;
            pending = loaned_;  // nothing was attempted past the open failure
        } catch (...) {
            ok = false;
            pending = loaned_;
        }
        loaned_ = std::move(pending);
        if (ok) {
            loan_active_ = false;
            destroy_captured_graphs();
            update_rdna2_rocblas_min_t();
            rt_info.vram_bytes[0] = model.vram_bytes[0] + ws[0].alloc_bytes;
            std::fprintf(stderr, "[glimmer] idle loan: restored\n");
        } else {
            // Keep loan_active_ set: the next IDLE_PAUSE retries the
            // pending tensors instead of serving on NULL pointers.
            std::fprintf(stderr, "[glimmer] idle loan: restore incomplete (%zu tensor(s) still evicted)\n",
                         loaned_.size());
            if (err) *err = "idle loan restore failed; engine weights may be incomplete";
        }
        return ok;
    }

    bool idle_loan_active() const { return loan_active_; }

    ~Impl() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
            if (ws[d].copy_out_stream) cudaStreamSynchronize(ws[d].copy_out_stream);
            if (ws[d].copy_in_stream) cudaStreamSynchronize(ws[d].copy_in_stream);
        }
        destroy_captured_graphs();
        h_df_anchor.reset();
        if (d_pen_rows || d_pen_ids || d_pen_cnts) {
            cudaSetDevice(model.num_gpus - 1);
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids)  { cudaFree(d_pen_ids);  d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            pen_cap = 0;
        }
        host_ffn_pool.reset();
        ev_op0.reset();
        ev_op1.reset();
        ev_tap[0].reset();
        ev_tap[1].reset();
        ev_tap_done.reset();
        ev_draft_out.reset();
        ev_stage_h2d[0].reset();
        ev_stage_h2d[1].reset();
        stage_h2d_dev = -1;
        stage_h2d_pending = false;
        if (emb_table_registered && !model.tok_embd.data.empty()) {
            cudaHostUnregister(const_cast<uint8_t*>(model.tok_embd.data.data()));
            emb_table_registered = false;
            d_emb_table = nullptr;
        }
        h_tok_ids.reset();
        h_emb.reset();
        h_out_ids.reset();
        h_out_acc.reset();
        h_stage_res.reset();
        h_slot_ids.reset();
        h_slot_pos.reset();
        h_batch_tokens.reset();
        h_df_cands.reset();
        h_df_cand_cnt.reset();
        h_df_gate.reset();
        h_df_ids_sel.reset();
        h_df_cand_q_sel.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
        if (!weight_slabs.empty()) {
            cudaSetDevice(0);
            for (void* p : weight_slabs) cudaFree(p);
            weight_slabs.clear();
        }
    }

    // ---- Unified Cleanroom Matrix Projection (Float / Q8_1 GEMV / Wide TC16 / 32 MiB Tiled TC Prefill) ----

    void maybe_apply_nvfp4_scale(DeviceWorkspace& w, const GpuMatrix& mat, float* y_f32, int T) {
        if (mat.qtype == 40 && mat.nvfp4_scale != 1.0f) {
            const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(mat.n_out);
            const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            k_scale_f32<<<blocks, 256, 0, w.stream>>>(y_f32, total, mat.nvfp4_scale);
        }
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 8 && T == prof_op_t_filter;
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1, is_batched_decode);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.qtype >= 0 && mat.qtype < 64 && prof_op_cat != 7) {
                qtype_stats[mat.qtype].ms += ms;
                qtype_stats[mat.qtype].calls += 1;
                qtype_stats[mat.qtype].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        if (!mat.d_ptr) {
            throw std::runtime_error("project_inner: matrix not resident (idle loan restore incomplete?)");
        }
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        const int qt = mat.qtype;

        // 1. Float matrices: F32 (0), F16 (1), BF16 (30) — with safe pre-SM80 tiled widening for BF16!
        if (is_float_qtype(qt)) {
            if (qt == 0) {
                if (!hip_wmma::gemm_f32(x_f32, static_cast<const float*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream)) {
                    throw CudaError("hip_wmma::gemm_f32 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            if (qt == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                if (!hip_wmma::gemm_f16(w.x_f16, static_cast<const __half*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                    throw CudaError("hip_wmma::gemm_f16 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            // qt == 30 (BF16)
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                    x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            if (!hip_wmma::gemm_bf16(reinterpret_cast<const __nv_bfloat16*>(w.x_f16),
                                     static_cast<const __nv_bfloat16*>(mat.d_ptr), y_f32,
                                     T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                throw CudaError("hip_wmma::gemm_bf16 failed N=" + std::to_string(N) +
                                " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        // 2b. Quantized decode T = 1..3 (all 22 quantized formats via direct Q8_1 DP4A GEMV).
        if (T <= 3) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 3. Quantized verify (T = 4..16), Wide-32/64 suffix, batched decode (T = 4..64),
        //    and RDNA2 (!has_wmma) Wave32 DP4A multi-token path (or T < 64 when opt-in rocBLAS HSH is active).
        if (T <= 16 || use_rdna2_dp4a_proj(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (allow_tc16(w) &&
                hip_wmma::dispatch_int8(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream,
                                        w.kv_part_o, w.kv_part_o_floats)) {
                maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 fallback failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 4. Prefill T > 16: 32 MiB (2 x 16 MiB) Double-Buffered Tiled Unpack + GEMM!
        const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;

        // 4a. RDNA3 / RDNA3.5 / RDNA4 BF16 Wave32 WMMA tiled prefill (zero rocBLAS!).
        if (w.has_wmma) {
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("BF16 tile unpack pool too small for K=" + std::to_string(K));
            }
            const float alpha = nvfp4_s;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__nv_bfloat16*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                if (!glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                    throw std::runtime_error("glimmer_dequant_tile_bf16 failed for qtype=" + std::to_string(qt));
                }
                if (!hip_wmma::gemm_bf16(x_bf16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, true)) {
                    throw CudaError("hip_wmma::gemm_bf16 tiled prefill failed qtype=" + std::to_string(qt));
                }
            }
            return;
        }

        // 4b. RDNA2 (gfx103x) FP16 tiled prefill (zero rocBLAS!).
        if (w.x_f16_fmt != ActBufFormat::Fp16) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.x_f16_fmt = ActBufFormat::Fp16;
            w.q8_1_valid = false;
        }
        int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__half)) /
                                             static_cast<size_t>(K));
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
        const bool use_rb_hsh = (w.rb_handle != nullptr && w.rb_c_f16 != nullptr && T > 0);
        if (use_rb_hsh) {
            const int max_rb_rows = static_cast<int>(w.rb_c_f16_elems / static_cast<size_t>(T));
            if (max_rb_rows < max_tile_rows) max_tile_rows = max_rb_rows;
        }
#endif
        if (max_tile_rows >= 64) max_tile_rows &= ~63;
        else if (max_tile_rows >= 16) max_tile_rows &= ~15;
        if (max_tile_rows < 1) {
            throw std::runtime_error("FP16 tile unpack pool too small for K=" + std::to_string(K));
        }
        const float alpha = nvfp4_s;
        for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
            const int tile_n = std::min(max_tile_rows, N - row0);
            auto* panel = reinterpret_cast<__half*>(
                w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
            if (pf_profile && T >= 96) pf_seg(5, true, w.stream);
            if (!glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                throw std::runtime_error("glimmer_dequant_tile_fp16 failed for qtype=" + std::to_string(qt));
            }
            if (pf_profile && T >= 96) pf_seg(5, false, w.stream);
            if (pf_profile && T >= 96) pf_seg(6, true, w.stream);
#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
            if (use_rb_hsh) {
                const float beta = 0.0f;
                rocblas_gemm_algo rb_algo = rocblas_gemm_algo_standard;
                int32_t rb_solution = 0;
                if (const auto* tuned_row = w.rb_tuning.closest(tile_n, K, T); tuned_row && tuned_row->tuned) {
                    rb_algo = rocblas_gemm_algo_solution_index;
                    rb_solution = tuned_row->solution;
                }
                const rocblas_status st = rocblas_gemm_ex(
                    w.rb_handle,
                    rocblas_operation_transpose,
                    rocblas_operation_none,
                    tile_n, T, K,
                    &alpha,
                    panel,      rocblas_datatype_f16_r, K,
                    w.x_f16,    rocblas_datatype_f16_r, K,
                    &beta,
                    w.rb_c_f16, rocblas_datatype_f16_r, tile_n,
                    w.rb_c_f16, rocblas_datatype_f16_r, tile_n,
                    rocblas_datatype_f32_r,
                    rb_algo, rb_solution, 0);
                if (st != rocblas_status_success) {
                    throw CudaError("rocblas_gemm_ex HSH FP16 tiled prefill failed status=" + std::to_string(int(st)));
                }
                const int total = T * tile_n;
                kernels::k_f16_tile_to_f32_strided<<<(total + 255) / 256, 256, 0, w.stream>>>(
                    w.rb_c_f16, y_f32, T, tile_n, N, row0);
            } else
#endif
            if (!hip_wmma::gemm_f16(w.x_f16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, false)) {
                throw CudaError("hip_wmma::gemm_f16 tiled prefill failed qtype=" + std::to_string(qt));
            }
            if (pf_profile && T >= 96) pf_seg(6, false, w.stream);
        }
    }

    // ---- Shared FFN Layer Helper (Hybrid CPU+GPU Overlap, Fused T=1..3 SwiGLU, TC16, and Prefill) ----

    void run_gpu_ffn_slice(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                           int T, int ff_dim, bool is_batched_decode) {
        const int H = model.cfg.n_embd;
        const bool can_fused_swiglu_gemv =
            (T >= 1 && T <= 3 &&
             !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
             !lw.wffn_down.nvfp4_prepacked &&
             !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
             lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f);

        prof_op_cat = 3;
        if (can_fused_swiglu_gemv) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (direct_q8_dn) {
                if (!glimmer_gemv_ffn_swiglu_to_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_to_q8_1 failed on layer " + std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_ffn_swiglu_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_q8_1 failed on layer " + std::to_string(l));
                }
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms;
                op_stats[3].calls += 2;
                op_stats[3].bytes += btot;
                if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                    lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                    qtype_stats[lw.wffn_gate.qtype].ms += ms;
                    qtype_stats[lw.wffn_gate.qtype].calls += 2;
                    qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                }
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                       w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_q8 = w.q8_1_valid;
        if (pf_profile && T >= 96) pf_seg(7, true, w.stream);
        static const bool fuse_q8_epi_ffn =
            (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
             std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
        const bool can_fuse_dn = fuse_q8_epi_ffn &&
                                 ((ff_dim & 31) == 0) &&
                                 will_use_q8_1_proj(w, lw.wffn_down, T, is_batched_decode);
        bool reuse_dn = false;
        project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, is_batched_decode);
        project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, is_batched_decode);
        if (can_fuse_dn) {
            kernels::launch_swiglu_quant_q8_1(
                w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * ff_dim, false, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            reuse_dn = true;
        } else {
            kernels::k_swiglu_inplace<<<(((T * ff_dim + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                w.ffn_g, w.ffn_u, T * ff_dim);
        }
        if (pf_profile && T >= 96) pf_seg(7, false, w.stream);
        prof_op_cat = 4;
        if (pf_profile && T >= 96) pf_seg(8, true, w.stream);
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, reuse_dn, is_batched_decode);
        if (pf_profile && T >= 96) pf_seg(8, false, w.stream);
        prof_op_cat = -1;
    }

    void run_ffn_and_post_norm(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool is_batched_decode,
                               bool emit_next_q8 = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, l, lw, T, cfg.n_ff, is_batched_decode);
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            return;
        }

        // Hybrid CPU+GPU overlapped FFN execution (2 private non-aliased slots!).
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;
        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        // 1. Kick off async D2H of normalized X on copy_out_stream.
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_x_ready.get(), w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_out_stream, w.ev_x_ready.get(), 0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.h_ffn_x[slot].get(), w.x_norm, x_bytes, cudaMemcpyDeviceToHost, w.copy_out_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_d2h_done.get(), w.copy_out_stream));

        // 2. Submit GPU FFN slice concurrently on w.stream while D2H + CPU FFN execute!
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }

        // 3. Wait for D2H X (and ensure previous H2D from h_ffn_y[slot] finished), then compute CPU FFN slice.
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_d2h_done.get()));
        if (w.slot_h2d_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_h2d_slot_done[slot].get()));
            w.slot_h2d_pending[slot] = false;
        }

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        p.a_act = nullptr; // Phase 2 quantizes act_mid safely per worker after barrier
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) {
            cpu_ffn_slice_worker(p, wid, nw);
        });

        // 4. Async H2D of Y_cpu into private d_y_cpu[slot] on copy_in_stream (after previous GPU read finished).
        if (w.slot_y_consumed_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_cpu_y_consumed[slot].get(), 0));
            w.slot_y_consumed_pending[slot] = false;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_done.get(), w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_slot_done[slot].get(), w.copy_in_stream));
        w.slot_h2d_pending[slot] = true;

        // 5. Sum Y_gpu + Y_cpu BEFORE post_ffw_norm (post_norm_eps = 1e-8f).
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_h2d_done.get(), 0));
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        if (emit_next_q8) {
            kernels::launch_residual_rmsnorm_q8_1(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_residual_rmsnorm(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_cpu_y_consumed[slot].get(), w.stream));
        w.slot_y_consumed_pending[slot] = true;
    }

    // ---- Solo Attention Helper (All 6 KV Formats + Stacked wkv + Split-KV + TC Flash Prefill) ----

    void write_solo_kv_only(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int kv_cap, KvMode lkv, kernels::KvCacheFmt lfmt,
                            bool kv_stacked) {
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, nullptr, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream);
            return;
        }
        const dim3 g(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>(T));
        const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
        switch (lkv) {
            case KvMode::Q8_0:
                kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q5_0:
                kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_0:
                kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_1:
                kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::NvFp4:
                kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Fp16:
            default:
                kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
        }
    }

#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
    // Exact FP32 prefill attention as two rocBLAS SGEMMs per key tile (scores, then value mix) with an
    // online-softmax kernel in between. One KV head at a time: its T * group query vectors are the GEMM
    // columns. Handles the linear Q8_0 global cache and the FP16 sliding-window ring. Returns false (caller
    // falls back to the tiled kernels) when the path does not apply or the scratch arenas are too small.
    bool run_gemm_prefill_attention(DeviceWorkspace& w, int l, int T, int sw_win, int kv_cap,
                                    KvMode lkv, float attn_scale) {
        if (gemm_attn_mode == 0 || w.rb_handle == nullptr || w.dev != 0 || model.num_gpus != 1) return false;
        if (paged_batch_active) return false;
        if (lkv != KvMode::Q8_0 && lkv != KvMode::Fp16) return false;
        const bool is_swa = (sw_win > 0);
        if (is_swa && gemm_attn_mode < 2) return false;
        const auto& cfg = model.cfg;
        const int D = cfg.head_dim;
        const int group = cfg.n_head / cfg.n_kv;
        const int R = T * group;
        const size_t state_floats = 2u * static_cast<size_t>(D) * static_cast<size_t>(R) + 2u * static_cast<size_t>(R);
        if (w.attn_tail == nullptr || state_floats > w.attn_tail_floats) return false;

        // Key tile: sliding-window layers favour small tiles (less masked work at the band edges); global
        // layers use the largest tile whose score matrix [tile x R] fits Arena B, capped where SGEMM peaks.
        int tile = is_swa ? 256 : ((R > 16384) ? 1024 : ((R > 8192) ? 2048 : 4096));
        const size_t fit_s = w.arena_b_floats / static_cast<size_t>(R);
        const size_t fit_kv = w.tile_deq_pool_bytes / (2u * static_cast<size_t>(D) * sizeof(float));
        const size_t fit = std::min(fit_s, fit_kv);
        while (tile > 64 && static_cast<size_t>(tile) > fit) tile >>= 1;
        if (static_cast<size_t>(tile) > fit) return false;

        float* qp = w.attn_tail;
        float* o = qp + static_cast<size_t>(D) * static_cast<size_t>(R);
        float* m = o + static_cast<size_t>(D) * static_cast<size_t>(R);
        float* lsum = m + R;
        float* s = w.branch;
        float* kt = reinterpret_cast<float*>(w.tile_deq_buf);
        float* vt = kt + static_cast<size_t>(tile) * static_cast<size_t>(D);
        const bool use_f16 = gemm_attn_fp16 && w.gemm_attn_qp16 != nullptr;
        __half* qp16 = w.gemm_attn_qp16;
        __half* kt16 = reinterpret_cast<__half*>(w.tile_deq_buf);
        __half* vt16 = kt16 + static_cast<size_t>(tile) * static_cast<size_t>(D);
        __half* s16 = reinterpret_cast<__half*>(w.branch);

        const int pos0 = solo_pos0;
        const int k_end_all = pos0 + T;
        const int k_beg_all = (is_swa && pos0 + 1 > sw_win) ? (pos0 + 1 - sw_win) : 0;
        const float one = 1.0f, zero = 0.0f;
        const unsigned n_pack = static_cast<unsigned>((static_cast<size_t>(R) * static_cast<size_t>(D) + 255u) / 256u);

        std::chrono::steady_clock::time_point dbg_t0;
        if (gemm_attn_debug) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            dbg_t0 = std::chrono::steady_clock::now();
        }
        for (int kvh = 0; kvh < cfg.n_kv; ++kvh) {
            if (use_f16) {
                kernels::k_gemm_attn_pack_q_f16<<<n_pack, 256, 0, w.stream>>>(
                    w.q, qp16, o, m, lsum, R, cfg.n_head, group, kvh, D, attn_scale);
            } else {
                kernels::k_gemm_attn_pack_q<<<n_pack, 256, 0, w.stream>>>(
                    w.q, qp, o, m, lsum, R, cfg.n_head, group, kvh, D, attn_scale);
            }
            for (int key0 = k_beg_all; key0 < k_end_all; key0 += tile) {
                const int n_keys = std::min(tile, k_end_all - key0);
                // Rows that can see at least one key of this tile (causal lower bound, window upper bound).
                const int row_lo = std::max(0, key0 - pos0);
                const int row_hi = is_swa ? std::min(T, key0 + n_keys + sw_win - 1 - pos0) : T;
                if (row_lo >= row_hi) continue;
                const int col0 = row_lo * group;
                const int n_cols = (row_hi - row_lo) * group;
                const unsigned n_deq = static_cast<unsigned>(
                    (static_cast<size_t>(n_keys) * static_cast<size_t>(D / 4) + 255u) / 256u);
                if (use_f16) {
                    if (lkv == KvMode::Q8_0) {
                        kernels::k_gemm_attn_deq_q8_f16<<<n_deq, 256, 0, w.stream>>>(
                            w.cache_k8[l], w.cache_v8[l], kt16, vt16, key0, n_keys, n_keys, kvh, cfg.n_kv, D, kv_cap);
                    } else {
                        kernels::k_gemm_attn_deq_f16_f16<<<n_deq, 256, 0, w.stream>>>(
                            w.cache_k[l], w.cache_v[l], kt16, vt16, key0, n_keys, kvh, cfg.n_kv, D, kv_cap);
                    }
                } else if (lkv == KvMode::Q8_0) {
                    kernels::k_gemm_attn_deq_q8<<<n_deq, 256, 0, w.stream>>>(
                        w.cache_k8[l], w.cache_v8[l], kt, vt, key0, n_keys, n_keys, kvh, cfg.n_kv, D, kv_cap);
                } else {
                    kernels::k_gemm_attn_deq_f16<<<n_deq, 256, 0, w.stream>>>(
                        w.cache_k[l], w.cache_v[l], kt, vt, key0, n_keys, kvh, cfg.n_kv, D, kv_cap);
                }
                if (use_f16) {
                    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
                    rocblas_gemm_algo scores_algo = rocblas_gemm_algo_standard;
                    int32_t scores_sol = 0;
                    if (const auto* tuned_row = w.rb_attn_tuning_f16.closest(n_keys, D, n_cols);
                        tuned_row && tuned_row->tuned) {
                        scores_algo = rocblas_gemm_algo_solution_index;
                        scores_sol = tuned_row->solution;
                    }
                    rocblas_status st = rocblas_gemm_ex(
                        w.rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                        n_keys, n_cols, D, &alpha, kt16, rocblas_datatype_f16_r, D,
                        qp16 + static_cast<size_t>(col0) * D, rocblas_datatype_f16_r, D,
                        &beta0, s16, rocblas_datatype_f16_r, n_keys,
                        s16, rocblas_datatype_f16_r, n_keys, rocblas_datatype_f32_r,
                        scores_algo, scores_sol, 0);
                    if (st != rocblas_status_success) {
                        throw CudaError("rocblas_gemm_ex FP16 attention scores failed status=" + std::to_string(int(st)));
                    }
                    kernels::k_gemm_attn_softmax_f16<<<static_cast<unsigned>(n_cols), 256, 0, w.stream>>>(
                        s16, o, m, lsum, pos0, col0, key0, n_keys, group, sw_win, D);
                    st = rocblas_gemm_ex(
                        w.rb_handle, rocblas_operation_none, rocblas_operation_none,
                        D, n_cols, n_keys, &alpha, vt16, rocblas_datatype_f16_r, D,
                        s16, rocblas_datatype_f16_r, n_keys,
                        &beta1, o + static_cast<size_t>(col0) * D, rocblas_datatype_f32_r, D,
                        o + static_cast<size_t>(col0) * D, rocblas_datatype_f32_r, D, rocblas_datatype_f32_r,
                        rocblas_gemm_algo_standard, 0, 0);
                    if (st != rocblas_status_success) {
                        throw CudaError("rocblas_gemm_ex FP16 attention values failed status=" + std::to_string(int(st)));
                    }
                    continue;
                }
                rocblas_status st;
                if (const auto* tuned_row = w.rb_attn_tuning.closest(n_keys, D, n_cols);
                    tuned_row && tuned_row->tuned) {
                    st = rocblas_gemm_ex(w.rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                                         n_keys, n_cols, D, &one, kt, rocblas_datatype_f32_r, D,
                                         qp + static_cast<size_t>(col0) * D, rocblas_datatype_f32_r, D,
                                         &zero, s, rocblas_datatype_f32_r, n_keys,
                                         s, rocblas_datatype_f32_r, n_keys, rocblas_datatype_f32_r,
                                         rocblas_gemm_algo_solution_index, tuned_row->solution, 0);
                } else {
                    st = rocblas_sgemm(w.rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                                       n_keys, n_cols, D, &one, kt, D, qp + static_cast<size_t>(col0) * D, D, &zero, s, n_keys);
                }
                if (st != rocblas_status_success) {
                    throw CudaError("rocblas attention scores failed status=" + std::to_string(int(st)));
                }
                kernels::k_gemm_attn_softmax<<<static_cast<unsigned>(n_cols), 256, 0, w.stream>>>(
                    s, o, m, lsum, pos0, col0, key0, n_keys, group, sw_win, D);
                if (const auto* tuned_row = w.rb_attn_tuning.closest(D, n_keys, n_cols);
                    tuned_row && tuned_row->tuned) {
                    st = rocblas_gemm_ex(w.rb_handle, rocblas_operation_none, rocblas_operation_none,
                                         D, n_cols, n_keys, &one, vt, rocblas_datatype_f32_r, D,
                                         s, rocblas_datatype_f32_r, n_keys,
                                         &one, o + static_cast<size_t>(col0) * D, rocblas_datatype_f32_r, D,
                                         o + static_cast<size_t>(col0) * D, rocblas_datatype_f32_r, D, rocblas_datatype_f32_r,
                                         rocblas_gemm_algo_solution_index, tuned_row->solution, 0);
                } else {
                    st = rocblas_sgemm(w.rb_handle, rocblas_operation_none, rocblas_operation_none,
                                       D, n_cols, n_keys, &one, vt, D, s, n_keys, &one, o + static_cast<size_t>(col0) * D, D);
                }
                if (st != rocblas_status_success) {
                    throw CudaError("rocblas attention values failed status=" + std::to_string(int(st)));
                }
            }
            kernels::k_gemm_attn_finish<<<n_pack, 256, 0, w.stream>>>(
                o, lsum, w.attn_out, R, cfg.n_head, group, kvh, D);
        }
        if (gemm_attn_debug) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - dbg_t0).count();
            gemm_attn_ms[is_swa ? 1 : 0] += ms;
            gemm_attn_calls[is_swa ? 1 : 0] += 1;
        }
        return true;
    }

    // Decode-width variant for the global layers at long context. With few query columns both SGEMMs
    // run fastest on key-major scores St[R x n_keys] (one row of R scores per key), so the scores are
    // Qp^T * Kt, the online softmax runs on that layout, and the value mix is a strided-batched SGEMM
    // over kGemmDecSlice-key slices (one SGEMM with a long inner dimension and few columns runs far
    // below the card's rate) whose partial products are then summed. Exact FP32 attention: only the
    // order of the floating-point sums differs from the split kernels.
    bool run_gemm_decode_attention(DeviceWorkspace& w, int l, int T, float attn_scale) {
        const auto& cfg = model.cfg;
        const int D = cfg.head_dim;
        const int group = cfg.n_head / cfg.n_kv;
        const int R = T * group;
        const size_t dr = static_cast<size_t>(D) * static_cast<size_t>(R);
        const size_t state_floats = 2u * dr + 2u * static_cast<size_t>(R);
        if (w.attn_tail == nullptr || state_floats > w.attn_tail_floats) return false;

        // Largest tile (a multiple of the slice) whose score matrix fits Arena B, whose K panel fits the
        // tile pool, and whose V panel, partial products and softmax partials fit the Arena A tail.
        int tile = kGemmDecMaxTile;
        for (; tile >= kGemmDecSlice; tile >>= 1) {
            const size_t t = static_cast<size_t>(tile);
            const size_t tail_need = state_floats + (t / kGemmDecSlice) * dr +
                                     (t / kernels::kGemmKmKeys) * static_cast<size_t>(R) +
                                     t * static_cast<size_t>(D);
            if (t * static_cast<size_t>(R) <= w.arena_b_floats &&
                t * static_cast<size_t>(D) * sizeof(float) <= w.tile_deq_pool_bytes &&
                tail_need <= w.attn_tail_floats) {
                break;
            }
        }
        if (tile < kGemmDecSlice) return false;

        float* qp = w.attn_tail;
        float* o = qp + dr;
        float* m = o + dr;
        float* lsum = m + R;
        float* part = lsum + R;
        float* red = part + static_cast<size_t>(tile / kGemmDecSlice) * dr;    // softmax partial max / sum
        float* vt = red + static_cast<size_t>(tile / kernels::kGemmKmKeys) * static_cast<size_t>(R);
        float* kt = reinterpret_cast<float*>(w.tile_deq_buf);
        float* st = w.branch;

        const int pos0 = solo_pos0;
        const int n_ctx = pos0 + T;
        const float one = 1.0f, zero = 0.0f;
        const unsigned n_pack = static_cast<unsigned>((dr + 255u) / 256u);
        const unsigned col_bd = (R < 256) ? static_cast<unsigned>(((R + 31) / 32) * 32) : 256u;
        const unsigned col_groups = (static_cast<unsigned>(R) + col_bd - 1u) / col_bd;
        const unsigned col_blocks = (static_cast<unsigned>(R) + 63u) / 64u;

        std::chrono::steady_clock::time_point dbg_t0;
        if (gemm_attn_debug) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            dbg_t0 = std::chrono::steady_clock::now();
        }
        for (int kvh = 0; kvh < cfg.n_kv; ++kvh) {
            kernels::k_gemm_attn_pack_q<<<n_pack, 256, 0, w.stream>>>(
                w.q, qp, o, m, lsum, R, cfg.n_head, group, kvh, D, attn_scale);
            for (int key0 = 0; key0 < n_ctx; key0 += tile) {
                const int n_keys = std::min(tile, n_ctx - key0);
                // The value product runs over whole slices: rows [n_keys, n_fill) of the V panel and of
                // the probabilities are zero, so the padding adds nothing.
                const int n_slices = (n_keys + kGemmDecSlice - 1) / kGemmDecSlice;
                const int n_fill = n_slices * kGemmDecSlice;
                const unsigned n_deq = static_cast<unsigned>(
                    (static_cast<size_t>(n_fill) * static_cast<size_t>(D / 4) + 255u) / 256u);
                kernels::k_gemm_attn_deq_q8<<<n_deq, 256, 0, w.stream>>>(
                    w.cache_k8[l], w.cache_v8[l], kt, vt, key0, n_keys, n_fill, kvh, cfg.n_kv, D, 0);
                rocblas_status st_rb = rocblas_sgemm(
                    w.rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                    R, n_keys, D, &one, qp, D, kt, D, &zero, st, R);
                if (st_rb != rocblas_status_success) {
                    throw CudaError("rocblas_sgemm decode attention scores failed status=" + std::to_string(int(st_rb)));
                }
                const int n_blocks = (n_fill + kernels::kGemmKmKeys - 1) / kernels::kGemmKmKeys;
                const dim3 km_grid(static_cast<unsigned>(n_blocks), col_groups);
                kernels::k_gemm_attn_km_max<<<km_grid, col_bd, 0, w.stream>>>(
                    st, red, pos0, key0, n_keys, R, group);
                kernels::k_gemm_attn_km_update<<<col_blocks, 64, 0, w.stream>>>(
                    red, o, m, lsum, n_blocks, R, D);
                kernels::k_gemm_attn_km_exp<<<km_grid, col_bd, 0, w.stream>>>(
                    st, m, red, pos0, key0, n_keys, n_fill, R, group);
                st_rb = rocblas_sgemm_strided_batched(
                    w.rb_handle, rocblas_operation_none, rocblas_operation_transpose,
                    D, R, kGemmDecSlice, &one,
                    vt, D, static_cast<rocblas_stride>(kGemmDecSlice) * D,
                    st, R, static_cast<rocblas_stride>(kGemmDecSlice) * R,
                    &zero, part, D, static_cast<rocblas_stride>(dr), n_slices);
                if (st_rb != rocblas_status_success) {
                    throw CudaError("rocblas_sgemm_strided_batched decode attention values failed status=" +
                                    std::to_string(int(st_rb)));
                }
                kernels::k_gemm_attn_km_post<<<n_pack, 256, 0, w.stream>>>(
                    part, red, o, lsum, static_cast<int>(dr), n_slices, n_blocks, R);
            }
            kernels::k_gemm_attn_finish<<<n_pack, 256, 0, w.stream>>>(
                o, lsum, w.attn_out, R, cfg.n_head, group, kvh, D);
        }
        if (gemm_attn_debug) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            gemm_attn_ms[2] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - dbg_t0).count();
            gemm_attn_calls[2] += 1;
        }
        return true;
    }
#endif

    void run_solo_attention(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int sw_win, int kv_cap,
                            KvMode lkv, kernels::KvCacheFmt lfmt, bool kv_stacked, float attn_scale) {
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);

        // 1. QK-norm + RoPE + KV write.
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, w.q, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream);
        } else {
            const dim3 g(static_cast<unsigned>(cfg.n_head + cfg.n_kv), static_cast<unsigned>(T));
            const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
            switch (lkv) {
                case KvMode::Q8_0:
                    kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q5_0:
                    kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_0:
                    kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_1:
                    kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::NvFp4:
                    kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Fp16:
                default:
                    kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
            }
        }

        // 2. Attention compute (419-TFLOPS FA2 TC prefill / 16:1 GQA TC Split-K / fallbacks).
        const bool gqa16_std = (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128);
        const bool do_split = use_kv_split && w.kv_part_o != nullptr && T >= 1 && T <= kMaxDraft && gqa16_std;
        const int splits = (T == 1)
                               ? ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t1, 8) : kv_splits_t1)
                               : ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t16, 8) : kv_splits_t16);
        const dim3 g1(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(splits));

#if defined(STRATA_GLIMMER_RDNA2_ROCBLAS) && STRATA_GLIMMER_RDNA2_ROCBLAS
        // 2r. RDNA2 rocBLAS FP32 matrix-multiply attention (exact): prefill chunks of >= kGemmAttnMinT rows
        // on every layer, decode widths on the global layers once the context is long.
        bool gemm_verify_pending = false;
        bool gemm_done = false;
        int gemm_bucket = (sw_win > 0) ? 1 : 0;
        if (T >= kGemmAttnMinT) {
            gemm_done = gqa16_std && run_gemm_prefill_attention(w, l, T, sw_win, kv_cap, lkv, attn_scale);
        } else if (sw_win == 0 && lkv == KvMode::Q8_0 && w.dev == 0 && gemm_decode_applies(T, solo_pos0)) {
            gemm_done = run_gemm_decode_attention(w, l, T, attn_scale);
            gemm_bucket = 2;
        }
        if (gemm_done) {
            if (!gemm_attn_verify) return;
            const size_t n = static_cast<size_t>(T) * static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            gemm_verify_a.resize(n);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(gemm_verify_a.data(), w.attn_out, n * sizeof(float),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            gemm_verify_pending = true;
        }
        struct GemmVerifyAtExit {
            GlimmerEngine::Impl& self; DeviceWorkspace& w; bool on; int bucket; size_t n;
            ~GemmVerifyAtExit() {
                if (!on) return;
                self.gemm_verify_b.resize(n);
                if (cudaMemcpyAsync(self.gemm_verify_b.data(), w.attn_out, n * sizeof(float),
                                    cudaMemcpyDeviceToHost, w.stream) != cudaSuccess ||
                    cudaStreamSynchronize(w.stream) != cudaSuccess) {
                    return;
                }
                const int k = bucket;
                for (size_t i = 0; i < n; ++i) {
                    const double a = self.gemm_verify_a[i], b = self.gemm_verify_b[i], d = std::fabs(a - b);
                    if (d > self.gemm_verify_max_diff[k]) self.gemm_verify_max_diff[k] = d;
                    if (std::fabs(b) > self.gemm_verify_max_ref[k]) self.gemm_verify_max_ref[k] = std::fabs(b);
                    self.gemm_verify_sq_diff[k] += d * d;
                    self.gemm_verify_sq_ref[k] += b * b;
                }
            }
        } gemm_verify_at_exit{*this, w, gemm_verify_pending, gemm_bucket,
                              static_cast<size_t>(T) * static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim)};
#endif

        // 2a. RDNA3 / RDNA3.5 / RDNA4 Wave32 FP16 WMMA FlashAttention-2 (Prefill T > 16, 13.6 KiB LDS).
        if (T > 16 && gqa16_std && w.has_wmma &&
            hip_fa::launch_flash_prefill_wmma(
                static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, kv_cap, attn_scale, w.stream)) {
            return;
        }

        switch (lkv) {
            case KvMode::Q8_0: {
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q5_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_1: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_q4_1(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q4_1_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::NvFp4: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_nvfp4(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Fp16:
            default: {
                if (T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
        }
    }

    // ---- Emit Logits (Fused Softcap+Argmax vs Raw Softcapped) ----

    void emit_target_logits(DeviceWorkspace& w, int T, LogitMode logit_mode, bool is_batched_decode = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        const int logit_rows = all_rows ? T : 1;
        const float* logit_x = w.x_norm + (all_rows ? 0 : static_cast<size_t>(T - 1) * static_cast<size_t>(H));

        const bool reuse_lm_q8 = (all_rows || T == 1) && w.q8_1_valid;
        prof_op_cat = 5;
        project(w, model.output_weight, logit_x, w.logits, logit_rows, reuse_lm_q8, is_batched_decode);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            kernels::launch_logits_epilogue_argmax(
                w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap, w.stream);
        } else {
            const int total = logit_rows * cfg.vocab_size;
            kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                w.logits, total, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    bool next_lm_wants_q8_1(const DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? T : 1;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return false;
        }
        return will_use_q8_1_proj(w, model.output_weight, logit_rows, is_batched_decode);
    }

    // ---- Solo Forward Pass ----

    void forward_target_body(int T, LogitMode logit_mode, bool capture_taps) {
        const bool pf_on = pf_profile && T >= 96;
        if (pf_on) pf_seg(4, true, ws[0].stream);
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(ws[0], model.layers[0].wq, T, false)) {
            kernels::launch_rmsnorm_q8_1(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(ws[0].q8_1), T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_rmsnorm(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                if (stage_h2d_pending) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                    stage_h2d_pending = false;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes,
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                stage_h2d_dev = 1;
                stage_h2d_pending = true;
                if (will_use_q8_1_proj(ws[1], lw.wq, T, false)) {
                    kernels::launch_rmsnorm_q8_1(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(ws[1].q8_1), T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            // Skip unread final-layer attention output & FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                if (pf_on) pf_seg(0, true, w.stream);
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                if (pf_on) pf_seg(0, false, w.stream);
                break;
            }

            // Q, K+V (stacked Q8_0 or split), Gate projections.
            if (pf_on) pf_seg(0, true, w.stream);
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            if (false && allow_tc16(w) && T >= 4 && T <= 16) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                 else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms; op_stats[0].calls += 4; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += 4; qtype_stats[12].bytes += btot;
                }
            } else if (kv_stacked && T >= 1 && T <= 3 && !prof_ops_active &&
                       !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                       !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                       lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, T, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wkv, w.x_norm, w.k, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            } else {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            if (pf_on) pf_seg(0, false, w.stream);
            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            if (pf_on) pf_seg(1, true, w.stream);
            run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);
            if (pf_on) pf_seg(1, false, w.stream);

            static const bool fuse_q8_epi =
                (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
                 std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
                        const bool can_fuse_wo = fuse_q8_epi && ((q_dim & 31) == 0) &&
                                     will_use_q8_1_proj(w, lw.wo, T, false);
            bool reuse_wo = false;
            if (can_fuse_wo) {
                kernels::launch_attn_gate_quant_q8_1(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            if (pf_on) pf_seg(2, true, w.stream);
            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);
            if (pf_on) pf_seg(2, false, w.stream);

            if (pf_on) pf_seg(3, true, w.stream);
            // Post-attention norm (post_norm_eps = 1e-8f) + FFN pre-norm (rms_eps = 1e-5f) + fused Q8_1!
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, T, false);
            if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN (hybrid CPU+GPU overlap or fused SwiGLU GEMV or TC16/prefill) + post-FFN norm (1e-8f) + fused Q8_1!
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, T, logit_mode, false)
                           : (!cross && will_use_q8_1_proj(w, model.layers[l + 1].wq, T, false));
            run_ffn_and_post_norm(w, l, lw, T, next_w, /*is_batched_decode=*/false, emit_next_q8);
            if (pf_on) pf_seg(3, false, w.stream);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDeviceToDevice, w.stream));
                } else if (tap_pinned) {
                    // Opt-in pinned-host bounce (#90) avoiding slow/stalling cudaMemcpyDefault on NODE topologies.
                    const size_t t_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_stage_res.get(), w.res, t_bytes, cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                    stage_h2d_dev = model.draft_device;
                    stage_h2d_pending = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (pf_on) pf_seg(4, false, ws[0].stream);
        if (compute_logits) {
            const int td = model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            emit_target_logits(ws[td], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
            }
            std::string err;
            if (!forward_paged_embeddings_slot(0, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged embedding ingest failed: " + err);
            }
            return;
        }
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        solo_pos0 = pos0;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        note_target_kv_write(pos0, T);
        forward_target_body(T, logit_mode, capture_taps);
    }

    void forward_target(const int32_t* token_ids, int T, int pos0,
                        LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target while batch slots are active");
            }
            std::string err;
            if (!forward_paged_tokens_slot(0, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged solo forward failed: " + err);
            }
            return;
        }
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed() && model.num_gpus == 1 && T <= kMaxSoloVerify;
        solo_pos0 = pos0;
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                               static_cast<size_t>(T) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                               static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }
        note_target_kv_write(pos0, T);

        auto run_target = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, ws[0].d_tok_ids, ws[0].res,
                    T, H, model.cfg.vocab_size, ws[0].stream, /*rms_norm=*/true, model.cfg.rms_eps);
            }
            forward_target_body(T, logit_mode, capture_taps);
        };

        // Per-width CUDA Graphs for W in {1, 2, 4, 8, 16, 32, 64} (single GPU, no CPU FFN split, not profiling).
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0 &&
            !gemm_decode_applies(T, pos0)) {
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool warm_lt = (T >= 16);
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                cudaGraph_t* raw_out = (capture_taps && T == kMaxDraft) ? &graph_verify16_raw : nullptr;
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, raw_out, warm_lt)) {
                    return;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, nullptr, warm_lt)) {
                    return;
                }
            }
        }
        run_target();
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || paged_batch_active || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        int target_tokens = std::min(max_ctx, needed_tokens);
        if (elastic_copy) {
            // Each growth reallocates and copies every global layer's K and V, so grow geometrically
            // (x1.5, 2048-token steps): a 262144-token context is reached in about ten steps.
            const int64_t geo = static_cast<int64_t>(kv_mapped_tokens) + (kv_mapped_tokens >> 1);
            const int64_t want = std::max<int64_t>(needed_tokens, geo);
            target_tokens = static_cast<int>(std::min<int64_t>(max_ctx, (want + 2047) / 2048 * 2048));
            // The copy reads the old buffers: nothing may still be writing them.
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (ws[d].stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
        }
        const size_t need_bytes = static_cast<size_t>(target_tokens) * rb;
        bool moved = false;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const uintptr_t base_k0 = w.vmm_k[l].base;
            const uintptr_t base_v0 = w.vmm_v[l].base;
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            const size_t add_est = (need_bytes * 2u > prev) ? (need_bytes * 2u - prev) : 0u;
            if (add_est > 0 && !repacked_entries.empty()) {
                size_t cur_free = 0, cur_tot = 0;
                if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&cur_free, &cur_tot) == cudaSuccess) {
                    const size_t floor_b = w.is_uma ? (2ull << 30) : (512ull << 20);
                    if (cur_free < add_est + floor_b) {
                        evict_repacked_for_vram(d, add_est + floor_b - cur_free);
                    }
                }
            }
            bool ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            if (!ok && !repacked_entries.empty()) {
                evict_repacked_for_vram(d, std::max<size_t>(add_est * 2u, 512ull << 20));
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            if (!ok) {
                throw std::runtime_error("HIP elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes += (now - prev);
            rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
            if (w.vmm_k[l].base != base_k0 || w.vmm_v[l].base != base_v0) {
                // Copy-growth moved the buffers: re-point the layer's cache at the new allocation.
                void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                if (global_kv_mode == KvMode::Fp16) {
                    w.cache_k[l] = static_cast<__half*>(pk);
                    w.cache_v[l] = static_cast<__half*>(pv);
                } else {
                    w.cache_k8[l] = static_cast<int8_t*>(pk);
                    w.cache_v8[l] = static_cast<int8_t*>(pv);
                }
                moved = true;
            }
        }
        // Captured graphs hold the old KV addresses in their kernel arguments.
        if (moved) destroy_captured_graphs();
        if (elastic_copy && std::getenv("GLIMMER_ELASTIC_DEBUG")) {
            std::fprintf(stderr, "[glimmer] elastic KV: %d -> %d tokens (%.1f MiB global KV)\n",
                         kv_mapped_tokens, target_tokens,
                         static_cast<double>(need_bytes) * 2.0 * n_global_layers / (1024.0 * 1024.0));
        }
        kv_mapped_tokens = target_tokens;
    }

    // Copy-growth KV only ever grew: after one long conversation the global KV kept its size and the
    // weights it had pushed out of the repacked layout stayed slow until a restart.  When a request
    // needs at most half of the allocated KV and some weights are waiting for room, give the tail of
    // the KV back (the tokens the request can still reuse are kept) and run the repack again.
    void maybe_shrink_kv(int needed_tokens) {
        if (!elastic_copy || kv_static_fallback || paged_batch_active) return;
        if (iq_repack_candidates == 0 || repacked_entries.size() >= iq_repack_candidates) return;
        const auto& cfg = model.cfg;
        const int64_t want = std::max<int64_t>(needed_tokens, kv_init_tokens);
        const int keep = static_cast<int>(std::min<int64_t>(max_ctx, (want + 2047) / 2048 * 2048));
        if (static_cast<int64_t>(keep) * 2 > kv_mapped_tokens) return;

        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t keep_bytes = static_cast<size_t>(keep) * rb;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            if (ws[d].stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            // A failed shrink leaves that buffer at its old size, which is still large enough.
            (void)w.vmm_k[l].shrink_copy(keep_bytes);
            (void)w.vmm_v[l].shrink_copy(keep_bytes);
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes -= (prev - now);
            void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
            void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
            if (global_kv_mode == KvMode::Fp16) {
                w.cache_k[l] = static_cast<__half*>(pk);
                w.cache_v[l] = static_cast<__half*>(pv);
            } else {
                w.cache_k8[l] = static_cast<int8_t*>(pk);
                w.cache_v8[l] = static_cast<int8_t*>(pv);
            }
        }
        std::fprintf(stderr, "[glimmer] elastic KV: %d -> %d tokens, repacking the weights that were waiting for room\n",
                     kv_mapped_tokens, keep);
        kv_mapped_tokens = keep;
        repack_iq_weights_on_gpu();
        // Captured graphs hold the old KV and weight addresses in their kernel arguments.
        destroy_captured_graphs();
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
    }

    // ---- Penalties & Verification Helpers ----

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) throw std::overflow_error("penalty entry count exceeds launch range");
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) throw std::overflow_error("penalty buffer capacity exceeds launch range");
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids)  cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids  = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t read_argmax_one() {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return h_out_ids.get()[0];
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.argmax_ids, model.cfg.vocab_size);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return h_out_ids.get()[0];
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(),
            w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
            static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<static_cast<unsigned>(count), 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        return read_argmax_ids(count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (h_draft_ids) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    // ---- DFlash-2 Tap Ingest & Proposal (with Fused Conv+Norm+Q8_1, Epilogue TopK16, & Host Selector) ----

    void ingest_draft_taps_body(int T) {
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, T, true);
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        ingest_draft_taps_body(T);
    }

    void target_verify16_body_gpu() {
        auto& w = ws[0];
        if (can_gpu_embed() && model.num_gpus == 1) {
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                kMaxDraft, model.cfg.n_embd, model.cfg.vocab_size, w.stream,
                /*rms_norm=*/true, model.cfg.rms_eps);
        }
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
    }

    void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));

        if (gpu_anchor_emb) {
            kernels::launch_gather_embed_one_f32(
                d_emb_table, model.tok_embd.qtype, w.df_anchor, w.df_x, H, cfg.vocab_size, w.stream);
        }
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
            w.df_x, w.df_mask_emb, M, H);
        // Layer 0 initial RMSNorm
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            // Pre-attention conv_proj + fused conv(side=0) + Q8_1 quantization
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, M) && !will_use_fp4_tc(w, dl.wk, M) &&
                                   !will_use_fp4_tc(w, dl.wv, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            if (false) {} else {
                project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);
            }

            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(M)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

            if (use_kv_split && w.kv_part_o != nullptr &&
                dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                if (false) {} else {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                }
            } else {
                kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)), 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                    w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale);
            }

            project(w, dl.wo, w.attn_out, w.branch, M, false);
            // Fused post-attn conv(side=1) + residual add + FFN RMSNorm!
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, w.stream, 0);

            // FFN pre-conv + fused conv(side=0) + Q8_1 quantization
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, M) && !will_use_fp4_tc(w, dl.wffn_up, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
            project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

            const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, M);
            if (dn_quant) {
                kernels::launch_swiglu_quant_q8_1(
                    w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), M * I, false, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                    w.ffn_g, w.ffn_u, M * I);
            }
            project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);

            // Fused post-FFN conv(side=1) + residual add + next layer attn_norm (or output_norm rows 1..15)!
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const bool lm_q8 = last_df && !is_float_qtype(model.output_weight_draft.qtype) &&
                               !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 1, dc.rms_eps, w.stream, norm_start);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        // Score n_sel rows against target LM head (when selector is on host, only compute draft_offer_k rows!).
        const int n_sel = gpu_sel_in_graph ? (M - 1) : std::min(draft_offer_k, M - 1);
        const bool reuse_lm_q8 = !is_float_qtype(model.output_weight_draft.qtype) &&
                                 !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
        project(w, model.output_weight_draft, w.df_norm, w.logits, n_sel, reuse_lm_q8);
        kernels::launch_logits_epilogue_topk16(
            w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
            n_sel, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream);
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, n_sel, false);
        if (gpu_sel_in_graph) {
            kernels::launch_dflash_selector_chain15(
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.stream);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        const auto& dc = model.df_cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        if (gpu_anchor_emb) {
            h_df_anchor.get()[0] = anchor_id;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                               static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
            if (gpu_sel_in_graph) {
                h_df_anchor.get()[0] = anchor_id;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, gpu_anchor_emb, gpu_sel_in_graph);
        };

        cudaGraph_t* raw_draft_out = (gpu_anchor_emb && gpu_sel_in_graph) ? &graph_draft_raw : nullptr;
        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }

        if (model.selector_on_host && host_selector.ready()) {
            const int n_sel = std::min(draft_offer_k, M - 1);
            // Host-RAM rank-256 chain selector (~17 KiB D2H, ~1 KiB H2D, saves ~197.3 MiB VRAM!).
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, static_cast<size_t>(n_sel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(n_sel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, static_cast<size_t>(n_sel) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));

            host_selector.select_chain15(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get(), n_sel);

            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_ids, h_df_ids_sel.get(), static_cast<size_t>(n_sel + 1) * sizeof(int32_t),
                cudaMemcpyHostToDevice, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_cand_q, h_df_cand_q_sel.get(), static_cast<size_t>(n_sel) * 16u * sizeof(float),
                cudaMemcpyHostToDevice, tw.stream));
            if (model.num_gpus == 2 && model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    tw.df_cands, h_df_cands.get(), static_cast<size_t>(n_sel) * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + (n_sel + 1));
        }

        // GPU-resident selector already executed inside draft_propose_body / graph_draft!

        if (model.num_gpus == 2 && model.draft_device != model.num_gpus - 1) {
            auto& tw = ws[model.num_gpus - 1];
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, 15u * 16u * sizeof(float),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64) Helpers ----

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        auto& w = ws[0];
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, model.cfg.n_kv, model.cfg.head_dim);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (const auto& c : copies) {
            const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
            const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
            for (int g = 0; g < n_global_layers; ++g) {
                auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + dst_off, pk + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + dst_off, pv + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
            }
        }
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        auto& w = ws[0];
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
        const size_t n_elems = static_cast<size_t>(hi - lo + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, src, n_elems * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            // Reclaim deferred releases after GPU sync, then evict idle Radix cache pages.
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) kv_pool.evict_idle_cached(need, 0);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            if (!prep.ok) {
                err = prep.err;
                return false;
            }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const size_t copy_tokens = static_cast<size_t>(std::min(n_tokens, batch_swa_cap));
        const size_t copy_bytes = copy_tokens * swa_rb;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
            auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pk + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pk + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pv + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pv + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
        }
    }

    // Core single-GPU paged forward body used for BOTH paged prefill (T tokens of 1 slot) and batched decode (B slots).
    void forward_paged_body(int B, const int32_t* d_sids, const int32_t* d_spos,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode) {
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(w, model.layers[0].wq, B, is_batched_decode)) {
            kernels::launch_rmsnorm_q8_1(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_rmsnorm(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                    project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                break;
            }

            // Q, K+V, Gate projections.
            const bool reuse_in_q8 = w.q8_1_valid;
            const float* kv_buf = w.k;
            if (kv_stacked && B >= 1 && B <= 3 &&
                !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, B, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
            } else {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                       256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }

            // QK-norm + RoPE + paged/per-slot-ring KV write.
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

            // Paged/SWA batched GQA attention WITH fused attn_gate sigmoid multiplication!
            kernels::launch_gqa_paged_batched_decode(
                lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);

            // Output projection + post-attn residual norm (1e-8f) + FFN pre-norm (1e-5f) + fused Q8_1!
            project(w, lw.wo, w.attn_out, w.branch, B, false, is_batched_decode);
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
            if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN + post-FFN residual norm (1e-8f) + fused Q8_1!
            const float* next_w = last_layer ? model.output_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr;
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                           : will_use_q8_1_proj(w, model.layers[l + 1].wq, B, is_batched_decode);
            run_ffn_and_post_norm(w, l, lw, B, next_w, is_batched_decode, emit_next_q8);

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    w.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    w.res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                    cudaMemcpyDeviceToDevice, w.stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            emit_target_logits(w, B, logit_mode, is_batched_decode);
        }
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        wait_h_emb();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
        h_emb_busy = true;
        h_emb_busy_dev = 0;

        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        return true;
    }

    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        return true;
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        kv_pool.release_from(0, 0, batch_fence);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        kv_pool.complete_release(batch_fence);
        if (!batch_slots_state.empty()) {
            batch_slots_state[0].all_tokens.clear();
            batch_slots_state[0].pos = 0;
            batch_slots_state[0].swa_oldest = 0;
            batch_slots_state[0].active = false;
        }
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    // ---- Batching Public API Implementations ----

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) {
            if (s.active) ++n;
        }
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.pen_hist.clear();
        if (paged_batch_active) {
            // Defer physical page release until post-sync fence so in-flight GPU ops never race.
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
            st.swa_oldest = 0;
            st.pos = 0;
            st.generated = 0;
        } else {
            invalidate_cache();
            st.all_tokens.clear();
            st.pos = 0;
            st.generated = 0;
        }
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err) {
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) {
            out_err = "slot out of range";
            return false;
        }
        if (prompt_ids.empty() || max_tokens < 1) {
            out_err = "empty prompt or invalid max_tokens";
            return false;
        }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) {
            out_err = "prompt exceeds max_context";
            return false;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) {
                out_err = "prompt token id out of vocab range";
                return false;
            }
        }
        if (opts.penalties_active()) {
            validate_penalties(opts);
        }

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);

        // Solo C1 fallback when paged_batch_active == false (parallel_slots == 1).
        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            // batch_step_impl asks for st.pos + 1 before each solo step, so copy-growth KV maps the prompt only.
            ensure_kv_mapped(std::min(max_ctx, n_prompt + (elastic_copy ? 1 : max_tokens)));

            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
            for (int off = 0; off < n_prompt; off += kMaxChunk) {
                const int chunk = std::min(kMaxChunk, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                             : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
            }
            st.opts = opts;
            st.rng.seed(opts.seed ? opts.seed : 42ULL);
            st.ze_seed = opts.seed ? opts.seed : 42ULL;
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());

            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
            }
            if (pen_on) st.pen_hist.push_back(tok);

            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        // Paged multi-request C2..C64 admission with CoW prefix sharing + intact-SWA verification!
        if (kv_pool.pending_release_pages > 0) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        int reused = 0;
        int best_src_slot = -1;
        // Search active/retained slots for longest prefix with BOTH valid global pages and intact SWA ring.
        const int max_share_lim = n_prompt - 1; // Always run at least the final prompt token to emit exact logits.
        for (int s = 0; s < parallel_slots; ++s) {
            if (s == slot) continue;
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim <= reused) continue;
            // Verify source SWA ring still holds [0..cand_lim-1] un-evicted (safe for exact SWA attention!).
            if (cand.swa_oldest > 0) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= reused || m > batch_swa_cap) continue;
            // Verify source slot has mapped global pages for the matched prefix.
            const int64_t need_pages = (m + 63) / 64;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < need_pages) continue;
            reused = m;
            best_src_slot = s;
        }

        if (reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                if (best_src_slot != slot) {
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                }
                out_reused_tokens = reused;
            } else {
                reused = 0;
            }
        }
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
        // Split [reused .. n_prompt-2] (prefill chunks) and [n_prompt-1] (T=1) so Slot 0 and
        // prefix-reusing Slots 1..N evaluate the final prompt token through the exact same T=1 path.
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        for (int off = reused; off < prefix_end; off += batch_prefill_chunk) {
            const int chunk = std::min(batch_prefill_chunk, prefix_end - off);
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
        }
        {
            const LogitMode lm = greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw;
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1, lm, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
        }

        st.opts = opts;
        st.rng.seed(opts.seed ? opts.seed : 42ULL);
        st.ze_seed = opts.seed ? opts.seed : 42ULL;
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) {
            tok = read_argmax_one();
        } else {
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        // Publish immutable full prompt pages into Radix prefix cache.
        if (n_prompt >= 64) {
            kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);
        }

        st.all_tokens = prompt_ids;
        st.swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap);
        out_first_token = tok;
        out_prompt_ms = (now_sec() - t0) * 1000.0;

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        if (!out_done) {
            st.active = true;
            st.pos = n_prompt;
            st.generated = 1;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
        } else {
            st.active = false;
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
        }
        return true;
    }

    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        // Solo C1 fallback when !paged_batch_active.
        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos,
                           greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        // Single-GPU multi-request batched decode (B in 1..64) with Bucketed CUDA Graphs {1, 2, 4, 8, 16, 32, 64}!
        auto& w = ws[0];
        const int B_actual = static_cast<int>(active.size());
        const int B_pad = batch_bucket(B_actual);
        const int bidx = batch_bucket_idx(B_pad);

        // 1. Prepare 1 new token page per active slot + stage token IDs (GPU gather) or embeddings & slot metadata.
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();
        bool all_greedy_no_pen = true;
        std::vector<int> step_slots;
        step_slots.reserve(static_cast<size_t>(B_actual));
        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            std::string perr;
            if (!prepare_slot_pages(s, st.pos, 1, perr)) {
                // Out of pages: gracefully terminate this slot so others continue safely.
                BatchSlotStep step;
                step.slot = s;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(s);
                continue;
            }
            const int lane = static_cast<int>(step_slots.size());
            step_slots.push_back(s);
            h_slot_ids.get()[lane] = s;
            h_slot_pos.get()[lane] = st.pos;
            if (gpu_emb) {
                h_tok_ids.get()[lane] = st.last_token;
            } else {
                model.dequant_embeddings_to_f32(&st.last_token, 1,
                                                h_emb.get() + static_cast<size_t>(lane) * static_cast<size_t>(H));
            }
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
        }
        const int B_run = static_cast<int>(step_slots.size());
        if (B_run == 0) return !out_steps.empty();

        const int B_exec = batch_bucket(B_run);
        const int exec_bidx = batch_bucket_idx(B_exec);
        for (int i = B_run; i < B_exec; ++i) {
            h_slot_ids.get()[i] = -1;
            h_slot_pos.get()[i] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[i] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(i) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        (void)bidx;

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (gpu_emb) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(B_exec) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        // 2. Execute bucketed CUDA graph (or eager if CPU FFN split / profiling active).
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        auto run_body = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                    B_exec, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
            }
            forward_paged_body(B_exec, w.d_slot_ids, w.d_slot_pos, lm, false, /*is_batched_decode=*/true);
        };
        if (!prof_ops_active && !has_cpu_ffn && exec_bidx >= 0) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_greedy[exec_bidx] : graph_batch_raw[exec_bidx];
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_greedy_state[exec_bidx] : graph_batch_raw_state[exec_bidx];
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/(B_exec >= 16))) {
                run_body();
            }
        } else {
            run_body();
        }

        // 3. Harvest emitted tokens per active slot.
        if (all_greedy_no_pen) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.d_batch_argmax,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        } else {
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                }
                h_batch_tokens.get()[i] = next_token(i, st.opts, st.rng);
            }
        }

        // 4. Advance slot state, emit BatchSlotStep, and defer-release finished slots.
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);

        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int32_t tok = h_batch_tokens.get()[i];
            st.pos += 1;
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
                kv_pool.release_from(s, 0, batch_fence);
                st.all_tokens.clear();
                st.pen_hist.clear();
            }
            out_steps.push_back(std::move(step));
        }
        return true;
    }

    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = 0.0;
        out_decode_s = 0.0;
        out_agg_tok_s = 0.0;
        out_p95_step_ms = 0.0;

        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        // Clear any leftover active slots.
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }

        out_generations.resize(static_cast<size_t>(C));
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer] run_batch_benchmark admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_times_ms;
        step_times_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const double t_dec0 = now_sec();
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            const double ts1 = now_sec();
            step_times_ms.push_back((ts1 - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        out_decode_s = now_sec() - t_dec0;
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0)
                            ? (static_cast<double>(decode_toks) / out_decode_s)
                            : 0.0;
        if (!step_times_ms.empty()) {
            std::sort(step_times_ms.begin(), step_times_ms.end());
            const size_t idx = std::min(step_times_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_times_ms.size()))) - 1);
            out_p95_step_ms = step_times_ms[idx];
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }
};

// ============================================================================
// Public GlimmerEngine API Definitions
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.elastic_explicit = true;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk) {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    uint64_t hash = 0;
    const bool have_hash = nc_file_hash(image_path, hash);
    const int dim = impl_->vision->proj_dim();
    if (have_hash) {
        const int dh0 = impl_->image_cache.disk_hits;
        if (const auto* hit = impl_->image_cache.get(hash)) {
            if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
                hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
                std::vector<float> emb(hit->bf16.size());
                for (size_t i = 0; i < hit->bf16.size(); ++i) {
                    const uint32_t bits = static_cast<uint32_t>(hit->bf16[i]) << 16;
                    std::memcpy(&emb[i], &bits, sizeof(float));
                }
                const bool from_disk = (impl_->image_cache.disk_hits > dh0);
                std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                             from_disk ? "disk" : "ram",
                             static_cast<unsigned long long>(hash), hit->tokens);
                ingest_embeddings(emb.data(), hit->tokens, pos0, on_chunk);
                out_tokens = hit->tokens;
                return true;
            }
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_file(image_path, res, err)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (have_hash && res.n_tokens > 0 && !res.emb.empty()) {
        std::vector<uint16_t> bf16(res.emb.size());
        for (size_t i = 0; i < res.emb.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &res.emb[i], sizeof(float));
            bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        impl_->image_cache.put(hash, bf16, res.n_tokens, true);
    }
    ingest_embeddings(res.emb.data(), res.n_tokens, pos0, on_chunk);
    out_tokens = res.n_tokens;
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("prefill_tokens exceeds max_context");
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off + chunk, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("ingest_embeddings exceeds max_context");
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off + chunk, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    inv_guard.disarm();
}

// ---- Golden-36 Exact Teacher-Forcing Evaluator ----

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->model.num_gpus - 1;
    auto& tw = impl_->ws[td];

    // Min-heap comparator: worst candidate (smaller logit, or equal logit & larger id) at top.
    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(), tw.logits,
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    // Position 0: prefill prompt_ids, compute raw softcapped logits on the final prompt token (row L-1).
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
    }
    record_pos(0);

    // Positions 1..tf_count-1: teacher-forced 1-token decode steps with cont_ids[0..tf_count-2].
    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }

    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

// ---- Solo Generation (DFlash-2 + Decoupled Standalone Adaptive Suffix Lookahead + Hybrid CPU/GPU FFN) ----

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 || start_pos + n_prompt + max_tokens > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (impl_->kv_corrupted && pos0_override > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }

    const bool use_dflash = impl_->model.df_cfg.enabled;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    {
        const int64_t df_pad = use_dflash ? impl_->model.df_cfg.block_size : 0;
        // Copy-growth KV follows the context: every decode round asks for pos + W before it writes.
        // Mapping all of max_tokens here would grow the KV to the whole context on the first request
        // (the server sends the room that is left as max_tokens) and evict every repacked matrix.
        const int64_t up_front = impl_->elastic_copy
            ? static_cast<int64_t>(start_pos) + n_prompt + df_pad + Impl::kMaxSoloVerify
            : static_cast<int64_t>(start_pos) + n_prompt + max_tokens + df_pad;
        impl_->maybe_shrink_kv(static_cast<int>(std::min<int64_t>(up_front, impl_->max_ctx)));
        impl_->ensure_kv_mapped(static_cast<int>(std::min<int64_t>(up_front, impl_->max_ctx)));
    }

    int cached = 0;
    if (!impl_->kv_corrupted && !impl_->paged_batch_active && pos0_override < 0 &&
        reuse_prefix && !impl_->cached_prompt.empty()) {
        const int lim = std::min(n_prompt - 1, static_cast<int>(impl_->cached_prompt.size()));
        while (cached < lim && impl_->cached_prompt[static_cast<size_t>(cached)] == prompt_ids[static_cast<size_t>(cached)]) {
            ++cached;
        }
        // Checkpoints past the common prefix belong to the continuation this request replaces.
        impl_->drop_swa_ckpts_after(cached);
        if (cached > 0 && impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0) {
            const int64_t earliest_target = std::max<int64_t>(
                0, static_cast<int64_t>(cached) + 1 - impl_->target_sw_win);
            if (earliest_target < impl_->target_swa_oldest) {
                // The ring no longer holds the window before the divergence.  The global layers still
                // hold every position, so a checkpoint of the ring is all that is missing.
                const int matched = cached;
                cached = impl_->restore_swa_ckpt(matched);
                if (cached > 0) {
                    std::fprintf(stderr, "[glimmer] prefix cache: %d tokens match, outside the sliding-window ring; "
                                         "resumed at %d from a checkpoint (%d to read)\n",
                                 matched, cached, n_prompt - cached);
                } else if (impl_->swa_ckpt_usable()) {
                    std::fprintf(stderr, "[glimmer] prefix cache: %d tokens match, outside the sliding-window ring "
                                         "and before any checkpoint; reading all %d\n", matched, n_prompt);
                }
            }
        }
        // No draft-KV check here: the prefill loop below re-ingests draft taps for every chunk
        // past tap_start_pos (n_prompt - draft_sw_win), at the chunk's absolute position, so the
        // draft ring's tail is rebuilt on a cache hit regardless of what the previous request's
        // generation evicted.  Zeroing `cached` on the old draft check destroyed the whole prefix
        // cache after any generation longer than the ring's slack (ring_cap - draft_sw_win -
        // block_size = 2080 - 2048 - 16 = 16 tokens): every follow-up re-read the whole prompt.
    } else {
        impl_->swa_ckpts.clear();   // no reuse: this request starts another lineage
    }
    if (cached == 0 && start_pos == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    // Prefill remaining prompt tokens in chunks of kMaxChunk (always computing logits only on final token!).
    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win)
        : 0;

    // A read cancelled between chunks leaves a consistent context ending at the last finished chunk.
    // Keep it: the same prompt sent again resumes there instead of starting over.
    auto keep_partial_read = [&](int done) {
        if (pos0_override >= 0 || impl_->paged_batch_active || done <= 0) return;
        if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
        impl_->cached_prompt.assign(prompt_ids.begin(), prompt_ids.begin() + done);
        inv_guard.disarm();
    };

    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (!is_last && pos0_override < 0 && impl_->swa_ckpt_due(pos, chunk)) {
            impl_->save_swa_ckpt(pos);
        }
#ifdef _WIN32
        if (!is_last || on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_prefill) {
                const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    keep_partial_read(off + chunk);
                    return {};
                }
            }
        }
#else
        if (on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
            if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                keep_partial_read(off + chunk);
                return {};
            }
        }
#endif
    }
    impl_->report_gemm_attn_debug();
    impl_->report_pf_profile();
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
    // One token before the prompt's end: a follow-up, and the same prompt sent again, both resume here.
    if (pos0_override < 0) impl_->save_swa_ckpt(n_prompt - 1);

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
            pen_hist = *penalty_prompt_override;
        } else if (!prompt_ids.empty()) {
            pen_hist.push_back(prompt_ids.back());
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    int32_t tok = 0;
    if (greedy_fast) {
        tok = impl_->read_argmax_one();
    } else {
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        if (impl_->use_ze_spec && opts.temperature > 0.0f) {
            const int td = impl_->model.num_gpus - 1;
            auto& w = impl_->ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                w.logits, nullptr, w.argmax_ids, nullptr,
                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                ze_seed, static_cast<uint64_t>(pos - 1));
            tok = impl_->read_argmax_one();
        } else {
            tok = impl_->next_token(0, opts, rng);
        }
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (pos0_override < 0 && !impl_->paged_batch_active) {
            impl_->cached_prompt = prompt_ids;
        } else {
            impl_->release_solo_paged_slot0();
            impl_->cached_prompt.clear();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    // Decoupled Suffix Lookahead: runs cleanly standalone (NO DFlash-2 required) AND chained ahead of DFlash-2!
    const bool suffix_active = impl_->use_suffix && (opts.temperature <= 0.0f || impl_->use_ze_spec);
    if (suffix_active) {
        impl_->suffix.reset(prompt_ids, tok);
    }
    // RDNA2 (no WMMA) pays for verify width: a round costs about 30 ms + 5.4 ms per token of width on
    // gfx1030, so one rejected Wide-32/64 guess costs as much as 4..12 DFlash-2 rounds.  Start a suffix
    // run narrow and double the width only after a round whose whole block was accepted.
    const bool suffix_slow_start = suffix_active && impl_->model.num_gpus == 1 && !impl_->ws[0].has_wmma;
    constexpr int kSuffixSlowStartW = 8;
    // Width 64 is only worth it when it stays on the DP4A path.
    const int suffix_w_max = (suffix_slow_start && impl_->rdna2_uses_rocblas_at(impl_->ws[0], 64)) ? 32 : 64;
    int suffix_w_cap = suffix_slow_start ? kSuffixSlowStartW : 64;
    const bool suffix_debug = suffix_active && std::getenv("GLIMMER_SUFFIX_DEBUG") != nullptr;
    auto suffix_note_width = [&](int W, int accepted, int offered) {
        if (suffix_debug) {
            std::fprintf(stderr, "[glimmer][suffix] W=%d accepted=%d offered=%d cap=%d cooldown=%d\n",
                         W, accepted, offered, suffix_w_cap, impl_->suffix.miss_cooldown());
        }
        if (!suffix_slow_start) return;
        if (accepted >= W - 1) {
            suffix_w_cap = std::min(suffix_w_max, suffix_w_cap * 2);
        } else if (accepted < std::min(W - 1, offered)) {
            suffix_w_cap = kSuffixSlowStartW; // the guess diverged
        }                                     // else: the source ran out, every real token was accepted
    };

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos,
                              greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                              capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = impl_->read_argmax_one();
        } else {
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            if (impl_->use_ze_spec && opts.temperature > 0.0f) {
                const int td = impl_->model.num_gpus - 1;
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos));
                next_tok = impl_->read_argmax_one();
            } else {
                next_tok = impl_->next_token(0, opts, rng);
            }
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    const int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        const bool can_cond_loop = false; (void)can_cond_loop;

        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            // Clean width-1 tail when fewer than df_verify_w slots remain before max_ctx (or 1 token left).
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(/*capture_taps=*/true)) break;
                continue;
            }

            /* CUDA-13 CondLoop disabled on HIP; uses standard HIP Graph DFlash-2 loop. */
            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_width = std::min({rem_ctx, max_wide_w, suffix_w_cap});
            if (suffix_active && max_allowed_width >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int copy_n = std::min(63, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide32() && rem_gen >= 16 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                // Wide-32 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int copy_n = std::min(31, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(
                    1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                const bool high_conf = sp.from_cursor || sp.matched_ctx_len >= 4 || (sp.from_gen && sp.draft_len >= 7);
                if (w_suf >= 4 && high_conf) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) {
                        draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    }
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos);
                if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                    draft_ids.resize(static_cast<size_t>(df_verify_w));
                }
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = prof ? now_sec() : 0.0;

            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/true);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else if (impl_->use_ze_spec) {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                } else {
                    verified = impl_->verify_tokens_leviathan(W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
                // Miss-cooldown hysteresis (same hooks as the CUDA engine).
                if (from_suffix) {
                    impl_->suffix.note_suffix_outcome(accepted);
                } else {
                    impl_->suffix.tick_dflash_round();
                }
            }
            if (from_suffix) suffix_note_width(W, accepted, sp.draft_len);
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (W in {1, 2, 4, 8, 16, 32, 64}, ZERO DFlash-2 required!).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_width = std::min({rem_ctx, max_wide_w, suffix_w_cap});
            SuffixPeekResult sp{};
            if (max_allowed_width >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                W = 64;
            } else if (sp.can_wide32() && rem_gen >= 16 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                W = 32;
            } else if (sp.has_draft()) {
                W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_width, 16));
            }
            if (W < 2) {
                impl_->suffix.tick_dflash_round();
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int copy_n = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < copy_n; ++i) {
                draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            }
            const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
            for (int i = copy_n; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                }
            }

            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0)
                                     ? (sp.tentative_cursor + commit_n)
                                     : -1;
            if (!step_tokens.empty()) {
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
                impl_->suffix.note_suffix_outcome(accepted);
            }
            suffix_note_width(W, accepted, sp.draft_len);
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        // Plain autoregressive T=1 decode (with fused logits epilogue + CUDA Graph).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(/*capture_taps=*/false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_qt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.qtype);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    impl_->report_gemm_attn_debug();
    if (pos0_override < 0 && !impl_->paged_batch_active) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
    } else {
        impl_->release_solo_paged_slot0();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens, out_err);
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::batch_cancel(int slot) {
    impl_->batch_cancel_impl(slot);
}

int GlimmerEngine::batch_active_count() const {
    return impl_->batch_active_count_impl();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

bool GlimmerEngine::evict_weights_for_loan(size_t need_bytes, size_t* freed_out,
                                           std::vector<std::pair<uint64_t, uint64_t>>* ranges_out,
                                           std::string* err) {
    return impl_->evict_weights_for_loan(need_bytes, freed_out, ranges_out, err);
}

bool GlimmerEngine::restore_idle_loan(std::string* err) {
    return impl_->restore_idle_loan(err);
}

bool GlimmerEngine::idle_loan_active() const {
    return impl_->idle_loan_active();
}

} // namespace strata::glimmer
