// tools/hip/tune_glimmer_rocblas.cpp - rocBLAS solution tuner for the Glimmer RDNA2 prefill GEMM.
//
// Glimmer's RDNA2 prefill (engine/src/glimmer/hip/glimmer_hip_engine.cu, project_inner 4b) dequantizes each
// weight tile to a 16 MiB FP16 panel and calls rocblas_gemm_ex as
//   C[tile_n x T] = panel^T * X,   FP16 in/out, FP32 accumulate, ldc = tile_n,
// with rocblas_gemm_algo_standard.  As in the main engine's prompt path, rocBLAS's default kernel pick on
// gfx103x can be far from the best kernel the library holds for the same shape; this tool enumerates the
// solutions (rocblas_gemm_ex_get_solutions), times them, checks each against the default kernel's output,
// and writes the winners as a table the engine reads through GLIMMER_ROCBLAS_TUNING.
//
// The engine's tile geometry: panel = 16 MiB (2 x 16 MiB pool), so max_tile_rows = floor(16 MiB / (2*K)),
// rounded down to a multiple of 64 (or 16 when < 64); the 16 MiB FP16 C scratch caps rows at 8M / T.  The
// GEMM is square in the panel, so the table is keyed on (tile_n, T, K) with ldc = tile_n.  T is the chunk
// width (2048 by default); the last tile of each matrix and any non-2048 chunk hits other T, so the tool
// measures a spread of T and the engine applies the nearest bucket (upstream's rule), with the neighbor
// check below rejecting a solution that refuses a nearby T.
//
// Solution indices are valid only for one GPU architecture and one rocBLAS build (full version string),
// so a table is calibrated on the card with the ROCm the engine runs with:
//   cmake --build build-glimmer-rdna2-clang --target tune_glimmer_rocblas
//   ./build-glimmer-rdna2-clang/tune_glimmer_rocblas --tuning-out tools/hip/gfx1030-rocblas-<version>.txt
// Defaults: the 6 dense shapes of Muse-Glimmer-1.5-30B (H=6656, FF=19968, 32 heads x 128, 2 KV heads,
// vocab 202048) at T = 64 ... 2048; --case T,tile_n,K adds one shape, --tokens overrides the buckets.
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
#define HIP_CHECK(call) do { const hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e)); std::exit(2); } } while (0)
#define RB_CHECK(call) do { const rocblas_status e = (call); if (e != rocblas_status_success) { \
    std::fprintf(stderr, "rocBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int) e); std::exit(2); } } while (0)

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Shape { int t, tile_n, k; };  // GEMM M=tile_n, N=T, K=K, ldc=tile_n
struct Options {
    std::vector<Shape> shapes;
    std::vector<int> tokens{64, 128, 256, 512, 768, 1024, 1536, 2048};
    std::string tuning_out;
    double min_gain = 1.05;
    bool explicit_shapes = false;
};
struct Err { double rel_l2 = 0, max_abs = 0; bool finite = true, ok = true; };
struct Row { Shape s; bool tuned; int solution; float default_ms, best_ms; };

constexpr int WARMUPS = 2, REPS = 3, TOP = 8;

uint16_t f16_bits(float x) { const __half h = __float2half_rn(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }
float f16_value(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }

std::vector<std::string> csv(const std::string& s) {
    std::vector<std::string> out; size_t b = 0;
    for (;;) {
        const size_t p = s.find(',', b);
        out.push_back(s.substr(b, p == std::string::npos ? p : p - b));
        if (p == std::string::npos) return out;
        b = p + 1;
    }
}
int positive(const std::string& s, const char* label) {
    char* e = nullptr; const long v = std::strtol(s.c_str(), &e, 10);
    if (s.empty() || !e || *e || v < 1 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", label, s.c_str()); std::exit(2);
    }
    return (int) v;
}
void usage(const char* p) {
    std::printf("Usage: %s [--case T,tile_n,K]... [--tokens T1,T2,...] [--min-gain 1.05] [--tuning-out PATH]\n", p);
    std::printf("Defaults: Muse-Glimmer-1.5-30B dense shapes at T = 64 ... 2048.\n");
}
Options options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing option value\n"); std::exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--case") {
            const auto f = csv(next());
            if (f.size() != 3) { std::fprintf(stderr, "--case expects T,tile_n,K\n"); std::exit(2); }
            o.shapes.push_back({positive(f[0], "T"), positive(f[1], "tile_n"), positive(f[2], "K")});
            o.explicit_shapes = true;
        } else if (a == "--tokens") {
            o.tokens.clear();
            for (const auto& x : csv(next())) o.tokens.push_back(positive(x, "token bucket"));
        } else if (a == "--min-gain") { o.min_gain = std::atof(next().c_str()); if (o.min_gain < 1.0) o.min_gain = 1.0; }
        else if (a == "--tuning-out") o.tuning_out = next();
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); std::exit(2); }
    }
    if (!o.explicit_shapes) {
        // Glimmer dense matrices (K, N) from the GGUF, K = dims[0]: attn_q / attn_gate 6656x4096,
        // attn_output 4096x6656, ffn_gate / ffn_up 6656x19968, ffn_down 19968x6656,
        // output (lm_head) 6656x202048.  (attn_q and attn_gate share K=6656 -> the same tile,
        // so the shape list is de-duplicated by K: one row per key, first wins.)
        // Tile size the engine calls with: panel rows floor(16 MiB / (2*K)), capped by the 16 MiB
        // FP16 C scratch (8M elements / T), rounded down to 64 (or 16 below 64).  The C cap never
        // binds at these chunk widths, so the tile depends on K only.
        auto tile_for = [](int k) {
            int m = std::min((16 * 1024 * 1024 / 2) / k, (8 * 1024 * 1024) / 2048);
            if (m >= 64) m &= ~63; else if (m >= 16) m &= ~15;
            return m;
        };
        const int nk[][2] = {{6656, 4096}, {4096, 6656},
                             {6656, 19968}, {19968, 6656}, {6656, 202048}};
        // (attn_q and attn_gate share K=6656 -> the same tile, so the shape list is
        // de-duplicated by (K, tile_n): one row per key, first wins.)
        for (const auto& p : nk)
            for (int t : o.tokens) {
                const int tile = tile_for(p[0]);
                if (tile >= 1) o.shapes.push_back({t, tile, p[0]});
            }
    }
    return o;
}

float time_ms(hipStream_t stream, hipEvent_t a, hipEvent_t b, const std::function<rocblas_status()>& f,
              int reps, bool& ok) {
    HIP_CHECK(hipEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) if (f() != rocblas_status_success) { ok = false; return 0; }
    HIP_CHECK(hipEventRecord(b, stream));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ok = true;
    return ms / reps;
}

// Candidate's FP16 output against the default kernel's, over the tile_n x T results.
Err compare(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, const Shape& s) {
    Err e; long double d2 = 0, r2 = 0; float max_ref = 0;
    const size_t nc = (size_t) s.tile_n * s.t;
    for (size_t i = 0; i < nc; ++i) {
        const float r = f16_value(ref[i]), g = f16_value(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) { e.finite = false; continue; }
        const double d = (double) g - r;
        d2 += (long double) d * d; r2 += (long double) r * r;
        e.max_abs = std::max(e.max_abs, std::abs(d)); max_ref = std::max(max_ref, std::abs(r));
    }
    e.rel_l2 = std::sqrt((double) (d2 / std::max(r2, 1e-300L)));
    const float ulp = std::ldexp(1.0f, (int) std::floor(std::log2(std::max(max_ref, 1e-30f))) - 10);
    e.ok = e.finite && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0 * ulp;
    return e;
}
}  // namespace

int main(int argc, char** argv) {
    const Options o = options(argc, argv);
    rocblas_handle h; RB_CHECK(rocblas_create_handle(&h));
    hipStream_t stream; HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    RB_CHECK(rocblas_set_stream(h, stream));
    char ver[128] = {0}; RB_CHECK(rocblas_get_version_string(ver, sizeof ver));
    int device = 0; hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&device)); HIP_CHECK(hipGetDeviceProperties(&prop, device));
    std::string arch(prop.gcnArchName); if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
    std::printf("meta device_arch=%s rocblas_version=%s shapes=%zu min_gain=%.3f\n",
                arch.c_str(), ver, o.shapes.size(), o.min_gain);
    hipEvent_t ea, eb; HIP_CHECK(hipEventCreate(&ea)); HIP_CHECK(hipEventCreate(&eb));

    std::vector<Row> rows;
    for (size_t ci = 0; ci < o.shapes.size(); ++ci) {
        const Shape& s = o.shapes[ci];
        const size_t na = (size_t) s.tile_n * s.k, nb = (size_t) s.t * s.k, nc = (size_t) s.tile_n * s.t;
        std::vector<uint16_t> ha(na), hb(nb);
        std::mt19937 rng(0x5A17C3u + (uint32_t) ci * 0x10001u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& x : ha) x = f16_bits(dist(rng));
        for (auto& x : hb) x = f16_bits(dist(rng));
        Buffer da(na * 2), db(nb * 2), dc(nc * 2);
        HIP_CHECK(hipMemcpy(da.p, ha.data(), na * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db.p, hb.data(), nb * 2, hipMemcpyHostToDevice));
        const float alpha = 1.0f, beta = 0.0f;
        // The engine's call: C[tile_n x T] = panel^T * X, FP16 out, ldc = tile_n.
        auto gemm = [&](rocblas_gemm_algo algo, int32_t sol) {
            return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.tile_n, s.t, s.k,
                                   &alpha, da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k,
                                   &beta, dc.p, rocblas_datatype_f16_r, s.tile_n, dc.p,
                                   rocblas_datatype_f16_r, s.tile_n, rocblas_datatype_f32_r, algo, sol, 0);
        };
        bool ok = true;
        for (int i = 0; i < WARMUPS; ++i) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
        const float default_ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0); }, REPS, ok);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> ref(nc);
        HIP_CHECK(hipMemcpy(ref.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
        std::printf("case T=%d tile_n=%d K=%d default_ms=%.4f\n", s.t, s.tile_n, s.k, default_ms);

        rocblas_int count = 0;
        auto solutions = [&](rocblas_int* list, rocblas_int* n) {
            return rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none,
                                                 s.tile_n, s.t, s.k, &alpha, da.p, rocblas_datatype_f16_r, s.k,
                                                 db.p, rocblas_datatype_f16_r, s.k, &beta, dc.p,
                                                 rocblas_datatype_f16_r, s.tile_n, dc.p,
                                                 rocblas_datatype_f16_r, s.tile_n, rocblas_datatype_f32_r,
                                                 rocblas_gemm_algo_solution_index, 0, list, n);
        };
        if (solutions(nullptr, &count) != rocblas_status_success || count <= 0) {
            std::printf("no_solutions T=%d tile_n=%d K=%d\n", s.t, s.tile_n, s.k);
            continue;
        }
        std::vector<rocblas_int> ids(count);
        RB_CHECK(solutions(ids.data(), &count));
        std::vector<std::pair<float, rocblas_int>> quick;
        for (rocblas_int id : ids) {
            if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, 1, ok);
            if (ok) quick.push_back({ms, id});
        }
        std::sort(quick.begin(), quick.end());
        rocblas_int best = 0; float best_ms = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < quick.size() && i < (size_t) TOP; ++i) {
            const rocblas_int id = quick[i].second;
            for (int w = 0; w < WARMUPS; ++w)
                if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) { ok = false; break; }
            if (!ok) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, REPS, ok);
            if (!ok) continue;
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> got(nc);
            HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
            Err e = compare(ref, got, s);
            // The engine applies a row to every T nearest its bucket, and a kernel can refuse a T it was
            // not measured at: the solution must also run at odd, smaller token counts.
            bool accepts_neighbors = true;
            for (int tn : {s.t - 1, s.t - 37, s.t - 63, s.t / 2 + 1}) {
                if (tn < 1) continue;
                const rocblas_status st = rocblas_gemm_ex(
                    h, rocblas_operation_transpose, rocblas_operation_none, s.tile_n, tn, s.k, &alpha, da.p,
                    rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, &beta, dc.p,
                    rocblas_datatype_f16_r, s.tile_n, dc.p, rocblas_datatype_f16_r, s.tile_n,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, id, 0);
                if (st != rocblas_status_success) { accepts_neighbors = false; break; }
            }
            HIP_CHECK(hipDeviceSynchronize());
            e.ok = e.ok && accepts_neighbors;
            std::printf("  solution=%d ms=%.4f gain=%.2f relative_l2=%.3g max_abs=%.3g %s%s\n", (int) id, ms,
                        default_ms / ms, e.rel_l2, e.max_abs, e.ok ? "ok" : "REJECT",
                        accepts_neighbors ? "" : " (refuses a smaller T)");
            if (e.ok && ms < best_ms) { best = id; best_ms = ms; }
        }
        if (std::isfinite(best_ms) && default_ms / best_ms >= o.min_gain) {
            std::printf("best T=%d tile_n=%d K=%d solution=%d ms=%.4f default_ms=%.4f gain=%.2f\n",
                        s.t, s.tile_n, s.k, (int) best, best_ms, default_ms, default_ms / best_ms);
            rows.push_back({s, true, (int) best, default_ms, best_ms});
        } else {
            std::printf("keep_default T=%d tile_n=%d K=%d (%zu solutions; best %.4f ms vs default %.4f)\n",
                        s.t, s.tile_n, s.k, quick.size(), best_ms, default_ms);
            rows.push_back({s, false, 0, default_ms, best_ms});
        }
    }

    if (!o.tuning_out.empty()) {
        std::ofstream f(o.tuning_out);
        if (!f) { std::fprintf(stderr, "cannot write tuning output: %s\n", o.tuning_out.c_str()); return 2; }
        f << "# rocBLAS solution indices for the Glimmer RDNA2 tiled prefill GEMM (C[tile_n x T] = panel^T * X,\n";
        f << "# FP16 in, FP16 out, FP32 compute, ldc = tile_n); valid for this architecture and rocBLAS build only\n";
        f << "# rows: glimmer tile_n K T solution  (solution: rocBLAS index, or `default` where its own choice measured best)\n";
        f << "STRATA_GLIMMER_ROCBLAS_TUNING_V1 " << arch << " " << ver << "\n";
        size_t tuned = 0;
        for (const auto& r : rows) {
            f << "glimmer " << r.s.tile_n << " " << r.s.k << " " << r.s.t << " ";
            if (r.tuned) { f << r.solution << "   # " << r.default_ms << " ms -> " << r.best_ms << " ms\n"; ++tuned; }
            else f << "default   # " << r.default_ms << " ms\n";
        }
        std::printf("wrote %zu rows (%zu with a solution) to %s\n", rows.size(), tuned, o.tuning_out.c_str());
    }
    HIP_CHECK(hipEventDestroy(ea)); HIP_CHECK(hipEventDestroy(eb));
    HIP_CHECK(hipStreamDestroy(stream)); RB_CHECK(rocblas_destroy_handle(h));
    return 0;
}
