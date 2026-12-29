// SPDX-License-Identifier: GPL-2.0-only
//
// mma_issue_rate.cu - register-resident tensor issue-rate probe for sm_120a.
//
// Complements probe/mma_rate.py: instead of cuBLAS (whose ratio moves with
// clocks and board power), this keeps everything in registers on one SM and
// measures FLOP/SM/clock with clock64(). It is a user-space CUDA program only:
// no driver install, no firmware or GPU register writes, no clock/power edits.
//
// Build (Windows or Linux):
//   nvcc -O3 -std=c++17 -arch=sm_120a -o mma_issue_rate mma_issue_rate.cu
//
// Run:
//   ./mma_issue_rate [--trials 63] [--json receipt.json]
//
// Verify SASS:
//   cuobjdump --dump-sass mma_issue_rate | grep HMMA
// Expect HMMA.16816.F16, HMMA.16816.F32 and HMMA.16816.F32.BF16.
//
// Method:
//   * one 256-thread CTA (8 warps) on one SM.
//   * 8 independent accumulator chains per warp, 256 steps x 64 rounds.
//   * inputs are packed 1.0; all output elements sum to the same closed form
//     (checked against 2,147,483,648.0 across the block in every trial).
//   * order of modes rotates each trial so drift affects all modes evenly.
//   * per-mode result is median FLOP/SM/clock across trials.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err__), __FILE__, __LINE__);        \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static constexpr int kThreads = 256;
static constexpr int kWarps = kThreads / 32;
static constexpr int kAccs = 8;        // independent accumulator chains per warp
static constexpr int kSteps = 256;     // MMA ops per accumulator per round
static constexpr int kRounds = 64;     // repeated rounds
static constexpr double kFlopsPerMma = 4096.0; // m16n8k16: 2*16*8*16

__device__ __forceinline__ void mma_f16_f16(uint32_t d[2], const uint32_t a[4],
                                            const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_f32(float d[4], const uint32_t a[4],
                                            const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_bf16_f32(float d[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// MODE 0: FP16 x FP16 -> FP16 accumulate
// MODE 1: FP16 x FP16 -> FP32 accumulate
// MODE 2: BF16 x BF16 -> FP32 accumulate
template <int MODE>
__global__ __launch_bounds__(kThreads, 1)
void bench_kernel(unsigned long long* cycles_out, float* check_out, int trial) {
    const uint32_t one = (MODE == 2) ? 0x3F803F80u : 0x3C003C00u; // packed 1.0
    uint32_t a[4] = {one, one, one, one};
    uint32_t b[2] = {one, one};
    float check = 0.0f;

    __syncthreads();
    const unsigned long long t0 = clock64();

    #pragma unroll 1
    for (int round = 0; round < kRounds; ++round) {
        if constexpr (MODE == 0) {
            uint32_t d[kAccs][2] = {};
            #pragma unroll 4
            for (int s = 0; s < kSteps; ++s) {
                #pragma unroll
                for (int k = 0; k < kAccs; ++k) mma_f16_f16(d[k], a, b);
            }
            #pragma unroll
            for (int k = 0; k < kAccs; ++k) {
                const __half* h = reinterpret_cast<const __half*>(&d[k][0]);
                check += __half2float(h[0]) + __half2float(h[1]) +
                         __half2float(h[2]) + __half2float(h[3]);
            }
        } else {
            float d[kAccs][4] = {};
            #pragma unroll 4
            for (int s = 0; s < kSteps; ++s) {
                #pragma unroll
                for (int k = 0; k < kAccs; ++k) {
                    if constexpr (MODE == 1) mma_f16_f32(d[k], a, b);
                    else mma_bf16_f32(d[k], a, b);
                }
            }
            #pragma unroll
            for (int k = 0; k < kAccs; ++k) {
                check += d[k][0] + d[k][1] + d[k][2] + d[k][3];
            }
        }
    }

    __syncthreads();
    const unsigned long long t1 = clock64();

    if (threadIdx.x == 0) cycles_out[trial] = t1 - t0;
    atomicAdd(check_out, check);
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static bool parse_args(int argc, char** argv, int* trials, std::string* json_path) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end || v < 1 || v > 4096) {
                std::fprintf(stderr, "Invalid --trials value\n");
                return false;
            }
            *trials = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            *json_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--trials N] [--json FILE]\n", argv[0]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int trials = 63;
    std::string json_path;
    if (!parse_args(argc, argv, &trials, &json_path)) return 2;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

    time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _MSC_VER
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char utc[32] = {};
    std::strftime(utc, sizeof(utc), "%Y-%m-%dT%H:%M:%SZ", &tm);

    const double total_mma = static_cast<double>(kWarps) * kAccs * kSteps * kRounds;
    const double total_flops = total_mma * kFlopsPerMma;
    const double expected_check =
        static_cast<double>(kThreads) * kRounds * kAccs * 4.0 * 16.0 * kSteps;

    unsigned long long* d_cycles = nullptr;
    float* d_check = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cycles, static_cast<size_t>(trials) * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_check, sizeof(float)));

    // Warm up all three kernels.
    CUDA_CHECK(cudaMemset(d_cycles, 0, static_cast<size_t>(trials) * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_check, 0, sizeof(float)));
    bench_kernel<0><<<1, kThreads>>>(d_cycles, d_check, 0);
    bench_kernel<1><<<1, kThreads>>>(d_cycles, d_check, 0);
    bench_kernel<2><<<1, kThreads>>>(d_cycles, d_check, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    static const char* kNames[3] = {"fp16_acc_fp16", "fp16_acc_fp32", "bf16_acc_fp32"};
    std::vector<double> samples[3];
    double checks[3] = {0.0, 0.0, 0.0};
    bool ok = true;

    for (int trial = 0; trial < trials; ++trial) {
        const int order[3] = {trial % 3, (trial + 1) % 3, (trial + 2) % 3};
        for (int m : order) {
            CUDA_CHECK(cudaMemset(d_cycles + trial, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_check, 0, sizeof(float)));
            if (m == 0) bench_kernel<0><<<1, kThreads>>>(d_cycles, d_check, trial);
            else if (m == 1) bench_kernel<1><<<1, kThreads>>>(d_cycles, d_check, trial);
            else bench_kernel<2><<<1, kThreads>>>(d_cycles, d_check, trial);
            CUDA_CHECK(cudaDeviceSynchronize());

            unsigned long long cycles = 0;
            float chk = 0.0f;
            CUDA_CHECK(cudaMemcpy(&cycles, d_cycles + trial, sizeof(cycles), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&chk, d_check, sizeof(chk), cudaMemcpyDeviceToHost));
            if (cycles == 0 || std::fabs(static_cast<double>(chk) - expected_check) >
                                   expected_check * 1e-6) {
                std::fprintf(stderr, "validation failure mode=%s trial=%d cycles=%llu check=%.1f expected=%.1f\n",
                             kNames[m], trial, cycles, chk, expected_check);
                ok = false;
            }
            if (trial == 0) checks[m] = chk;
            samples[m].push_back(total_flops / static_cast<double>(cycles));
        }
    }

    cudaFree(d_cycles);
    cudaFree(d_check);
    if (!ok) return 3;

    struct Stats { double median, lo, hi; };
    Stats stats[3];
    for (int m = 0; m < 3; ++m) {
        std::vector<double> sorted = samples[m];
        std::sort(sorted.begin(), sorted.end());
        stats[m] = {median_of(samples[m]), sorted.front(), sorted.back()};
    }
    const double ratio_f16 = stats[1].median / stats[0].median;
    const double ratio_bf16 = stats[2].median / stats[0].median;

    std::printf("device=%s cc=%d.%d sm_count=%d driver_cuda=%d runtime_cuda=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                driver_ver, runtime_ver);
    std::printf("trials=%d warps=%d accumulators_per_warp=%d steps=%d rounds=%d\n",
                trials, kWarps, kAccs, kSteps, kRounds);
    for (int m = 0; m < 3; ++m) {
        std::printf("%s: flop_per_sm_clk median=%.2f min=%.2f max=%.2f check=%.1f\n",
                    kNames[m], stats[m].median, stats[m].lo, stats[m].hi, checks[m]);
    }
    std::printf("ratios: fp16_fp32/fp16_fp16=%.4f bf16_fp32/fp16_fp16=%.4f\n",
                ratio_f16, ratio_bf16);

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        if (!f) {
            std::fprintf(stderr, "Cannot write %s\n", json_path.c_str());
            return 4;
        }
        f.setf(std::ios::fixed);
        f.precision(4);
        f << "{\n";
        f << "  \"schema\": \"gpu-unlock.mma-issue-rate.v1\",\n";
        f << "  \"captured_utc\": \"" << utc << "\",\n";
        f << "  \"device\": \"" << prop.name << "\",\n";
        f << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        f << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
        f << "  \"driver_cuda_api\": " << driver_ver << ",\n";
        f << "  \"runtime_cuda\": " << runtime_ver << ",\n";
        f << "  \"probe\": {\"warps\": " << kWarps << ", \"accumulators_per_warp\": " << kAccs
          << ", \"steps\": " << kSteps << ", \"rounds\": " << kRounds
          << ", \"trials\": " << trials << ", \"flop_per_mma\": " << kFlopsPerMma
          << ", \"total_flops_per_trial\": " << total_flops << "},\n";
        f << "  \"results\": {\n";
        for (int m = 0; m < 3; ++m) {
            f << "    \"" << kNames[m] << "\": {\"flop_per_sm_clk_median\": " << stats[m].median
              << ", \"min\": " << stats[m].lo << ", \"max\": " << stats[m].hi << "}"
              << (m == 2 ? "\n" : ",\n");
        }
        f << "  },\n";
        f << "  \"ratios\": {\"fp16_acc_fp32_vs_fp16\": " << ratio_f16
          << ", \"bf16_acc_fp32_vs_fp16\": " << ratio_bf16 << "},\n";
        f << "  \"validation\": {\"expected_check\": " << expected_check
          << ", \"observed_check\": [" << checks[0] << ", " << checks[1] << ", " << checks[2] << "]}\n";
        f << "}\n";
        std::printf("json=%s\n", json_path.c_str());
    }
    return 0;
}
