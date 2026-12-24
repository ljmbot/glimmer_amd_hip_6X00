// hip/glimmer_rocblas_tuning.hpp - rocBLAS solution table for the RDNA2 tiled prefill GEMM.
//
// The RDNA2 prefill GEMM (project_inner 4b in glimmer_hip_engine.cu) dequantizes a weight tile to a
// 16 MiB FP16 panel and calls rocblas_gemm_ex as C[tile_n x T] = panel^T * X (FP16 in/out, FP32
// accumulate, ldc = tile_n) with rocblas_gemm_algo_standard.  rocBLAS's default kernel pick on gfx103x
// can be far from the best kernel the library holds for the same shape; tools/tune_glimmer_rocblas.cpp
// enumerates the solutions, times them, checks each against the default output, and writes the winners
// as a table.  The engine reads it through GLIMMER_ROCBLAS_TUNING (a file path).  Solution indices are
// valid for one architecture and one rocBLAS build (its full version string), and the table carries
// both; any other pair is refused and the default kernels run.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer::rocblas_tuning {

struct Row {
    int tile_n = 0;
    int k = 0;
    int t_bucket = 0;
    bool tuned = false;   // false: the default kernel measured best at this bucket (bounds neighbours' reach)
    int solution = 0;     // rocBLAS solution indices can be negative
};

class Table {
public:
    /// `expected_version`: rocblas_get_version_string() of the library the engine runs with.
    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              std::string& err) {
        std::ifstream input(path);
        if (!input) {
            err = "cannot open rocBLAS tuning file";
            return false;
        }
        bool saw_header = false;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, arch, version, extra;
                if (!(row >> magic >> arch >> version) || (row >> extra) ||
                    magic != "STRATA_GLIMMER_ROCBLAS_TUNING_V1") {
                    err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                    return false;
                }
                if (arch != expected_arch) {
                    err = "rocBLAS tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                if (version != expected_version) {
                    err = "rocBLAS version mismatch: file=" + version + " runtime=" + expected_version;
                    return false;
                }
                arch_ = std::move(arch);
                version_ = std::move(version);
                saw_header = true;
                continue;
            }
            std::string type, solution, extra;
            Row parsed;
            if (!(row >> type >> parsed.tile_n >> parsed.k >> parsed.t_bucket >> solution) || (row >> extra) ||
                type != "glimmer" || parsed.tile_n <= 0 || parsed.k <= 0 || parsed.t_bucket <= 0) {
                err = "invalid rocBLAS tuning row at line " + std::to_string(line_number);
                return false;
            }
            if (solution != "default") {
                char* end = nullptr;
                const long value = std::strtol(solution.c_str(), &end, 10);
                if (!end || *end || value < INT_MIN || value > INT_MAX) {
                    err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                    return false;
                }
                parsed.tuned = true;
                parsed.solution = (int) value;
            }
            for (const auto& existing : rows_) {
                if (existing.tile_n == parsed.tile_n && existing.k == parsed.k &&
                    existing.t_bucket == parsed.t_bucket) {
                    // A duplicate key keeps the first row and drops this one: a stray
                    // duplicate must not refuse a table that is otherwise usable.
                    std::fprintf(stderr,
                                 "[glimmer][rocblas-tuning] duplicate row at line %zu dropped (kept first)\n",
                                 line_number);
                    goto next_row;
                }
            }
            rows_.push_back(parsed);
        next_row:;
        }
        if (!saw_header) {
            err = "rocBLAS tuning file has no header";
            return false;
        }
        return true;
    }

    /// The row of this (tile_n, K) whose token bucket is nearest to t (the smaller bucket on a tie);
    /// null when the shape has no row at all (never measured).  A `default` row says the default kernel
    /// measured best there, so a tuned neighbour's solution reaches no further than halfway to it.
    const Row* closest(int tile_n, int k, int t) const {
        const Row* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.tile_n != tile_n || row.k != k) continue;
            const int64_t distance = row.t_bucket >= t ? int64_t(row.t_bucket) - t : int64_t(t) - row.t_bucket;
            if (distance < best_distance || (distance == best_distance && row.t_bucket < best->t_bucket)) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    const std::vector<Row>& rows() const { return rows_; }
    const std::string& arch() const { return arch_; }
    const std::string& version() const { return version_; }

private:
    std::string arch_;
    std::string version_;
    std::vector<Row> rows_;
};

}  // namespace strata::glimmer::rocblas_tuning
