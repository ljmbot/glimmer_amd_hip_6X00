// tools/hip/tune_glimmer_attn.cpp - rocBLAS solution tuner for the Glimmer RDNA2 prefill
// attention GEMMs (run_gemm_prefill_attention in glimmer_hip_engine.cu).
//
// Two GEMMs per key tile, one KV head at a time (columns = T * group):
//   scores  S[n_keys x n_cols]  = Kt^T[head_dim x n_keys] * Qp[head_dim x n_cols]
//   values  O[head_dim x n_cols] += Vt[head_dim x n_keys] * P[n_keys x n_cols]
// The FP32 path calls rocblas_sgemm (library default pick); the opt-in FP16 path
// (GLIMMER_GEMM_ATTN_FP16) calls rocblas_gemm_ex HSH with FP32 accumulate.
// rocblas_sgemm has no solution API, so the tuner enumerates solutions with
// rocblas_gemm_ex_get_solutions for FP32 in/out and FP16 in (FP16 out for
// scores, FP32 out for values), verifies each candidate against the default
// kernel's output and that it accepts nearby n_cols (the causal mask makes
// n_cols vary continuously), and writes winners as a table the engine reads
// through GLIMMER_ATTN_ROCBLAS_TUNING. Same row format as the projection
// table: glimmer <M> <K> <N bucket> <solution|default>, where for scores
// M = n_keys, K = head_dim, and for values M = head_dim, K = n_keys.
// Solution indices are valid only for one GPU architecture and one rocBLAS
// build, so a table is calibrated on the card with the ROCm the engine runs
// with:
//   cmake --build build-glimmer-rdna2-opt --target tune_glimmer_attn
//   ./build-glimmer-rdna2-opt/tune_glimmer_attn --tuning-out \
//       terminal/tools/hip/gfx1030-rocblas-attn-5.2.0.dabb6df2b9.txt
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
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
};

struct Shape { int m, n, k; bool scores; bool f16; };  // scores: A transposed; f16: FP16 inputs
struct Options {
    std::vector<Shape> shapes;
    std::string tuning_out;      // FP32 rows: scores + values
    std::string tuning_out_f16;  // FP16 rows: scores only
    double min_gain = 1.05;
};
struct Err { double rel_l2 = 0, max_abs = 0; bool finite = true, ok = true; };
struct Row { Shape s; bool tuned; int solution; float default_ms, best_ms; };

constexpr int WARMUPS = 2, REPS = 3, TOP = 8;
constexpr int HEAD_DIM = 128;

uint16_t f16_bits(float x) { __half h = __float2half_rn(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }
float f16_value(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }

void usage(const char* p) {
    std::printf("Usage: %s [--scores|--values] M,N,K [--f16] ... [--min-gain 1.05] [--tuning-out PATH]\n", p);
    std::printf("Defaults: attention tiles (n_keys 256/1024/2048/4096) at N buckets 256..65536, FP16 scores + FP32 scores/values.\n");
}

Options options(int argc, char** argv) {
    Options o;
    bool scores = true, f16 = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing option value\n"); std::exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--scores") scores = true;
        else if (a == "--values") scores = false;
        else if (a == "--f16") f16 = true;
        else if (a == "--f32") f16 = false;
        else if (a == "--case") {
            // M,N,K
            const std::string v = next();
            int m = 0, n = 0, k = 0; char junk = 0;
            if (std::sscanf(v.c_str(), "%d,%d,%d%c", &m, &n, &k, &junk) != 3 || m < 1 || n < 1 || k < 1) {
                std::fprintf(stderr, "invalid --case: %s\n", v.c_str()); std::exit(2);
            }
            o.shapes.push_back({m, n, k, scores, f16});
        } else if (a == "--min-gain") { o.min_gain = std::atof(next().c_str()); if (o.min_gain < 1.0) o.min_gain = 1.0; }
        else if (a == "--tuning-out") o.tuning_out = next();
        else if (a == "--tuning-out-f16") o.tuning_out_f16 = next();
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); std::exit(2); }
    }
    if (o.shapes.empty()) {
        const int tiles[] = {256, 1024, 2048, 4096};
        const int buckets[] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536};
        for (int t : tiles) for (int b : buckets) {
            o.shapes.push_back({t, b, HEAD_DIM, true, true});   // scores FP16
            o.shapes.push_back({t, b, HEAD_DIM, true, false});  // scores FP32
            o.shapes.push_back({HEAD_DIM, b, t, false, false}); // values FP32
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

// Candidate's output against the default kernel's, over the m x n results (as float).
Err compare(const std::vector<float>& ref, const std::vector<float>& got) {
    Err e; long double d2 = 0, r2 = 0; float max_ref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i], g = got[i];
        if (!std::isfinite(r) || !std::isfinite(g)) { e.finite = false; continue; }
        const double d = (double) g - r;
        d2 += (long double) d * d; r2 += (long double) r * r;
        e.max_abs = std::max(e.max_abs, std::abs(d)); max_ref = std::max(max_ref, std::abs(r));
    }
    e.rel_l2 = std::sqrt((double) (d2 / std::max(r2, 1e-300L)));
    const float ulp = std::ldexp(1.0f, (int) std::floor(std::log2(std::max(max_ref, 1e-30f))) - 10);
    e.ok = e.finite && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0f * ulp;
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
        const bool out_f32 = !s.scores;  // values: FP32 out; scores: same type as input
        const int lda = s.scores ? s.k : s.m;
        const size_t na = (size_t) s.k * s.m, nb = (size_t) s.k * s.n, nc = (size_t) s.m * s.n;
        std::vector<float> ha(na), hb(nb);
        std::mt19937 rng(0xA77E010u + (uint32_t) ci * 0x10001u);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (auto& x : ha) x = dist(rng);
        for (auto& x : hb) x = dist(rng);
        Buffer da_f(na * 4), db_f(nb * 4), dc_f(nc * 4);
        HIP_CHECK(hipMemcpy(da_f.p, ha.data(), na * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db_f.p, hb.data(), nb * 4, hipMemcpyHostToDevice));
        std::vector<uint16_t> ha16(na), hb16(nb);
        for (size_t i = 0; i < na; ++i) ha16[i] = f16_bits(ha[i]);
        for (size_t i = 0; i < nb; ++i) hb16[i] = f16_bits(hb[i]);
        Buffer da16(na * 2), db16(nb * 2), dc16(nc * 2), dc32(nc * 4);
        HIP_CHECK(hipMemcpy(da16.p, ha16.data(), na * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db16.p, hb16.data(), nb * 2, hipMemcpyHostToDevice));

        const float alpha = 1.0f, beta = 0.0f;
        const rocblas_operation ta = s.scores ? rocblas_operation_transpose : rocblas_operation_none;
        auto gemm = [&](rocblas_gemm_algo algo, int32_t sol, int nn = -1) {
            const int n = nn > 0 ? nn : s.n;
            void* out = s.f16 ? (out_f32 ? (void*) dc32.p : (void*) dc16.p) : (void*) dc_f.p;
            if (!s.f16) {
                return rocblas_gemm_ex(h, ta, rocblas_operation_none, s.m, n, s.k,
                                       &alpha, static_cast<const float*>(da_f.p), rocblas_datatype_f32_r, lda,
                                       static_cast<const float*>(db_f.p), rocblas_datatype_f32_r, s.k,
                                       &beta, static_cast<float*>(out), rocblas_datatype_f32_r, s.m,
                                       static_cast<float*>(out), rocblas_datatype_f32_r, s.m,
                                       rocblas_datatype_f32_r, algo, sol, 0);
            }
            return rocblas_gemm_ex(h, ta, rocblas_operation_none, s.m, n, s.k,
                                   &alpha, da16.p, rocblas_datatype_f16_r, lda,
                                   db16.p, rocblas_datatype_f16_r, s.k,
                                   &beta, out,
                                   out_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r, s.m,
                                   out, out_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r, s.m,
                                   rocblas_datatype_f32_r, algo, sol, 0);
        };
        bool ok = true;
        for (int i = 0; i < WARMUPS; ++i) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
        const float default_ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0); }, REPS, ok);
        HIP_CHECK(hipDeviceSynchronize());
        void* out = s.f16 ? (out_f32 ? (void*) dc32.p : (void*) dc16.p) : (void*) dc_f.p;
        std::vector<float> ref(nc);
        HIP_CHECK(hipMemcpy(ref.data(), out, nc * (s.f16 && !out_f32 ? 2 : 4), hipMemcpyDeviceToHost));
        if (s.f16 && !out_f32) for (size_t i = 0; i < nc; ++i) ref[i] = f16_value((uint16_t) ref[i]);
        std::printf("case %s M=%d N=%d K=%d %s default_ms=%.4f\n",
                    s.scores ? "scores" : "values", s.m, s.n, s.k, s.f16 ? "FP16" : "FP32", default_ms);

        rocblas_int count = 0;
        auto solutions = [&](rocblas_int* list, rocblas_int* n) {
            if (!s.f16) {
                return rocblas_gemm_ex_get_solutions(h, ta, rocblas_operation_none, s.m, s.n, s.k,
                    &alpha, static_cast<const float*>(da_f.p), rocblas_datatype_f32_r, lda,
                    static_cast<const float*>(db_f.p), rocblas_datatype_f32_r, s.k,
                    &beta, static_cast<float*>(out), rocblas_datatype_f32_r, s.m,
                    static_cast<float*>(out), rocblas_datatype_f32_r, s.m,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, list, n);
            }
            return rocblas_gemm_ex_get_solutions(h, ta, rocblas_operation_none, s.m, s.n, s.k,
                &alpha, da16.p, rocblas_datatype_f16_r, lda,
                db16.p, rocblas_datatype_f16_r, s.k,
                &beta, out, out_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r, s.m,
                out, out_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r, s.m,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, list, n);
        };
        if (solutions(nullptr, &count) != rocblas_status_success || count <= 0) {
            std::printf("no_solutions %s M=%d N=%d K=%d %s\n",
                        s.scores ? "scores" : "values", s.m, s.n, s.k, s.f16 ? "FP16" : "FP32");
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
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, REPS, ok);
            if (!ok) continue;
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got(nc);
            HIP_CHECK(hipMemcpy(got.data(), out, nc * (s.f16 && !out_f32 ? 2 : 4), hipMemcpyDeviceToHost));
            if (s.f16 && !out_f32) for (size_t j = 0; j < nc; ++j) got[j] = f16_value((uint16_t) got[j]);
            Err e = compare(ref, got);
            // The engine applies a row to every n_cols nearest its bucket, and a kernel can refuse a
            // nearby n_cols it was not measured at: the solution must also run at smaller n_cols.
            bool accepts_neighbors = true;
            for (int nn : {s.n - 1, s.n - 37, s.n - 63, s.n / 2 + 1}) {
                if (nn < 1) continue;
                if (gemm(rocblas_gemm_algo_solution_index, id, nn) != rocblas_status_success) { accepts_neighbors = false; break; }
            }
            HIP_CHECK(hipDeviceSynchronize());
            e.ok = e.ok && accepts_neighbors;
            std::printf("  solution=%d ms=%.4f gain=%.2f relative_l2=%.3g max_abs=%.3g %s%s\n", (int) id, ms,
                        default_ms / ms, e.rel_l2, e.max_abs, e.ok ? "ok" : "REJECT",
                        accepts_neighbors ? "" : " (refuses a smaller N)");
            if (e.ok && ms < best_ms) { best = id; best_ms = ms; }
        }
        if (std::isfinite(best_ms) && default_ms / best_ms >= o.min_gain) {
            std::printf("best %s M=%d N=%d K=%d %s solution=%d ms=%.4f default_ms=%.4f gain=%.2f\n",
                        s.scores ? "scores" : "values", s.m, s.n, s.k, s.f16 ? "FP16" : "FP32",
                        (int) best, best_ms, default_ms, default_ms / best_ms);
            rows.push_back({s, true, (int) best, default_ms, best_ms});
        } else {
            std::printf("keep_default %s M=%d N=%d K=%d %s (%zu solutions; best %.4f ms vs default %.4f)\n",
                        s.scores ? "scores" : "values", s.m, s.n, s.k, s.f16 ? "FP16" : "FP32",
                        quick.size(), best_ms, default_ms);
            rows.push_back({s, false, 0, default_ms, best_ms});
        }
    }

    auto write_table = [&](const char* path, bool want_f16) {
        if (path[0] == '\0') return;
        std::ofstream f(path);
        if (!f) { std::fprintf(stderr, "cannot write tuning output: %s\n", path); std::exit(2); }
        f << "# rocBLAS solution indices for the Glimmer RDNA2 prefill attention GEMMs (scores: S[n_keys x n_cols] = Kt^T * Qp;\n";
        f << "# values: O[head_dim x n_cols] += Vt * P; FP32 accumulate). Valid for this architecture and rocBLAS build only.\n";
        f << "# rows: glimmer <M> <K> <N bucket> <solution>   (scores: M=n_keys, K=head_dim; values: M=head_dim, K=n_keys)\n";
        f << "# " << (want_f16 ? "FP16 scores rows only (GLIMMER_ATTN_ROCBLAS_TUNING_F16)." : "FP32 scores and values rows (GLIMMER_ATTN_ROCBLAS_TUNING).") << "\n";
        f << "STRATA_GLIMMER_ROCBLAS_TUNING_V1 " << arch << " " << ver << "\n";
        size_t written = 0, tuned = 0;
        for (const auto& r : rows) {
            if (r.s.f16 != want_f16) continue;
            f << "glimmer " << r.s.m << " " << r.s.k << " " << r.s.n << " ";
            if (r.tuned) { f << r.solution << "   # " << r.default_ms << " ms -> " << r.best_ms << " ms\n"; ++tuned; }
            else f << "default   # " << r.default_ms << " ms\n";
            ++written;
        }
        std::printf("wrote %zu rows (%zu with a solution) to %s\n", written, tuned, path);
    };
    write_table(o.tuning_out.c_str(), false);
    write_table(o.tuning_out_f16.c_str(), true);
    HIP_CHECK(hipEventDestroy(ea)); HIP_CHECK(hipEventDestroy(eb));
    RB_CHECK(rocblas_destroy_handle(h));
    return 0;
}
