
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <cfloat>

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << cudaGetErrorString(err) << "\n"; \
        std::exit(1); \
    } \
} while (0)

constexpr int D = 384;
constexpr int K = 5;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int TILE = 1024;
constexpr int REPEATS = 20;

using Clock = std::chrono::steady_clock;

struct Candidate {
    float score;
    int id;
};

static_assert(sizeof(Candidate) == 8,
              "Unexpected candidate size");

__host__ __device__
bool better(Candidate a, Candidate b) {
    return a.score > b.score ||
           (a.score == b.score && a.id < b.id);
}

void normalize(float* v) {
    float norm = 0.0f;

    for (int j = 0; j < D; ++j)
        norm += v[j] * v[j];

    norm = std::sqrt(norm);

    if (norm > 0)
        for (int j = 0; j < D; ++j)
            v[j] /= norm;
}

// Sequential CPU reference.
void cpuSearch(const float* data,
               const float* query,
               float* scores, int n) {

    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;

        for (int j = 0; j < D; ++j)
            sum += data[(size_t)i * D + j] * query[j];

        scores[i] = sum;
    }
}

std::vector<int> cpuTopK(
    const std::vector<float>& scores) {

    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);

    std::partial_sort(
        ids.begin(), ids.begin() + K, ids.end(),
        [&](int a, int b) {
            return better(
                Candidate{scores[a], a},
                Candidate{scores[b], b});
        });

    ids.resize(K);
    return ids;
}

// Original naive CUDA baseline.
__global__ void naiveSearch(
    const float* data, const float* query,
    float* scores, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    float sum = 0.0f;

    for (int j = 0; j < D; ++j)
        sum += data[(size_t)i * D + j] * query[j];

    scores[i] = sum;
}

// Original warp-optimized CUDA baseline.
__global__ void warpSearch(
    const float* data, const float* query,
    float* scores, int n) {

    __shared__ float q[D];

    for (int j = threadIdx.x; j < D; j += blockDim.x)
        q[j] = query[j];

    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x / 32;
    int i = blockIdx.x * WARPS + warp;

    if (i >= n) return;

    float sum = 0.0f;

    for (int j = lane; j < D; j += 32)
        sum += data[(size_t)i * D + j] * q[j];

    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(
            0xffffffff, sum, offset);

    if (lane == 0)
        scores[i] = sum;
}

// V2: aligned 128-bit vectorized memory loads.
// Each lane processes three float4 values.
__global__ void vectorizedSearch(
    const float4* data,
    const float4* query,
    float* scores, int n) {

    __shared__ float4 q[D / 4];

    for (int j = threadIdx.x;
         j < D / 4; j += blockDim.x)
        q[j] = query[j];

    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x / 32;
    int i = blockIdx.x * WARPS + warp;

    if (i >= n) return;

    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    float sw = 0.0f;

    const float4* row =
        data + (size_t)i * (D / 4);

    #pragma unroll
    for (int j = lane; j < D / 4; j += 32) {

        float4 a = row[j];
        float4 b = q[j];

        sx = fmaf(a.x, b.x, sx);
        sy = fmaf(a.y, b.y, sy);
        sz = fmaf(a.z, b.z, sz);
        sw = fmaf(a.w, b.w, sw);
    }

    float sum = (sx + sy) + (sz + sw);

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(
            0xffffffff, sum, offset);

    if (lane == 0)
        scores[i] = sum;
}

// Parallel block-wide maximum candidate.
__device__ Candidate blockMaximum(
    Candidate value,
    Candidate* shared) {

    int tid = threadIdx.x;

    shared[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            Candidate other = shared[tid + stride];

            if (better(other, shared[tid]))
                shared[tid] = other;
        }

        __syncthreads();
    }

    Candidate result = shared[0];
    __syncthreads();

    return result;
}

// Stage 1: exact local Top-K for every tile.
__global__ void localTopK(
    const float* scores,
    Candidate* output,
    int n) {

    __shared__ Candidate shared[THREADS];
    __shared__ int selected[K];

    int tid = threadIdx.x;
    int begin = blockIdx.x * TILE;
    int end = min(begin + TILE, n);

    for (int rank = 0; rank < K; ++rank) {

        Candidate best{-FLT_MAX, 2147483647};

        for (int i = begin + tid;
             i < end; i += blockDim.x) {

            bool excluded = false;

            for (int j = 0; j < rank; ++j)
                if (selected[j] == i)
                    excluded = true;

            if (!excluded) {
                Candidate c{scores[i], i};

                if (better(c, best))
                    best = c;
            }
        }

        Candidate winner = blockMaximum(best, shared);

        if (tid == 0) {
            selected[rank] = winner.id;
            output[blockIdx.x * K + rank] = winner;
        }

        __syncthreads();
    }
}

// Stage 2: merge tile candidates on the GPU.
__global__ void mergeTopK(
    const Candidate* input,
    Candidate* output,
    int count) {

    __shared__ Candidate shared[THREADS];
    __shared__ int selected[K];

    int tid = threadIdx.x;
    int begin = blockIdx.x * TILE;
    int end = min(begin + TILE, count);

    for (int rank = 0; rank < K; ++rank) {

        Candidate best{-FLT_MAX, 2147483647};

        for (int i = begin + tid;
             i < end; i += blockDim.x) {

            Candidate c = input[i];

            bool excluded = false;

            for (int j = 0; j < rank; ++j)
                if (selected[j] == c.id)
                    excluded = true;

            if (!excluded && better(c, best))
                best = c;
        }

        Candidate winner = blockMaximum(best, shared);

        if (tid == 0) {
            selected[rank] = winner.id;
            output[blockIdx.x * K + rank] = winner;
        }

        __syncthreads();
    }
}

// Hierarchical GPU Top-K.
// Only the final K candidates need to leave the GPU.
Candidate* launchGpuTopK(
    const float* scores,
    Candidate* bufferA,
    Candidate* bufferB,
    int n) {

    int blocks = (n + TILE - 1) / TILE;

    localTopK<<<blocks, THREADS>>>(
        scores, bufferA, n);

    Candidate* current = bufferA;
    Candidate* next = bufferB;

    int count = blocks * K;

    while (count > K) {

        blocks = (count + TILE - 1) / TILE;

        mergeTopK<<<blocks, THREADS>>>(
            current, next, count);

        count = blocks * K;

        std::swap(current, next);
    }

    return current;
}

void launchScoring(
    int mode,
    float* data,
    float* query,
    float* scores,
    int n) {

    if (mode == 0) {
        naiveSearch<<<
            (n + THREADS - 1) / THREADS,
            THREADS>>>(
                data, query, scores, n);

    } else if (mode == 1) {
        warpSearch<<<
            (n + WARPS - 1) / WARPS,
            THREADS>>>(
                data, query, scores, n);

    } else {
        vectorizedSearch<<<
            (n + WARPS - 1) / WARPS,
            THREADS>>>(
                reinterpret_cast<float4*>(data),
                reinterpret_cast<float4*>(query),
                scores, n);
    }
}

template<typename F>
float gpuBenchmark(F launch) {

    cudaEvent_t start, stop;

    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 5; ++i)
        launch();

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(start));

    for (int i = 0; i < REPEATS; ++i)
        launch();

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;

    CHECK(cudaEventElapsedTime(
        &ms, start, stop));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return ms / REPEATS;
}

template<typename F>
double wallBenchmark(F operation, int repeats) {

    operation();

    auto start = Clock::now();

    for (int i = 0; i < repeats; ++i)
        operation();

    auto end = Clock::now();

    return std::chrono::duration<
        double, std::milli>(end - start).count()
        / repeats;
}

float maxError(
    const std::vector<float>& a,
    const std::vector<float>& b) {

    float error = 0.0f;

    for (size_t i = 0; i < a.size(); ++i)
        error = std::max(
            error, std::abs(a[i] - b[i]));

    return error;
}

int main(int argc, char** argv) {

    int n = argc > 1
        ? std::atoi(argv[1])
        : 1000000;

    if (n < K || n > 10000000) {
        std::cerr << "Invalid dataset size\n";
        return 1;
    }

    size_t bytes =
        (size_t)n * D * sizeof(float);

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << std::fixed
              << std::setprecision(4);

    std::cout
        << "\n========================================\n"
        << " ADVANCED CUDA VECTOR SEARCH V2\n"
        << "========================================\n";

    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Vectors: " << n << "\n";
    std::cout << "Dimensions: " << D << "\n";
    std::cout << "Dataset: " << bytes / 1e6
              << " MB\n";

    std::cout << "\nGenerating normalized vectors...\n";

    std::vector<float> data((size_t)n * D);
    std::vector<float> query(D);

    std::vector<float> cpu(n);
    std::vector<float> naive(n);
    std::vector<float> warp(n);
    std::vector<float> advanced(n);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);

    for (float& x : data) x = dist(rng);
    for (float& x : query) x = dist(rng);

    for (int i = 0; i < n; ++i)
        normalize(data.data() + (size_t)i * D);

    normalize(query.data());

    float *dData, *dQuery, *dScores;

    CHECK(cudaMalloc(&dData, bytes));
    CHECK(cudaMalloc(&dQuery, D * sizeof(float)));
    CHECK(cudaMalloc(&dScores, n * sizeof(float)));

    int tiles = (n + TILE - 1) / TILE;

    size_t candidateBytes =
        (size_t)tiles * K * sizeof(Candidate);

    Candidate *bufferA, *bufferB;

    CHECK(cudaMalloc(&bufferA, candidateBytes));
    CHECK(cudaMalloc(&bufferB, candidateBytes));

    CHECK(cudaMemcpy(
        dData, data.data(), bytes,
        cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(
        dQuery, query.data(), D * sizeof(float),
        cudaMemcpyHostToDevice));

    // CPU scoring benchmark.
    double cpuMs = wallBenchmark([&]() {
        cpuSearch(
            data.data(), query.data(),
            cpu.data(), n);
    }, 5);

    // Three CUDA scoring implementations.
    float naiveMs = gpuBenchmark([&]() {
        launchScoring(0, dData, dQuery, dScores, n);
    });

    CHECK(cudaMemcpy(
        naive.data(), dScores,
        n * sizeof(float),
        cudaMemcpyDeviceToHost));

    float warpMs = gpuBenchmark([&]() {
        launchScoring(1, dData, dQuery, dScores, n);
    });

    CHECK(cudaMemcpy(
        warp.data(), dScores,
        n * sizeof(float),
        cudaMemcpyDeviceToHost));

    float advancedMs = gpuBenchmark([&]() {
        launchScoring(2, dData, dQuery, dScores, n);
    });

    CHECK(cudaMemcpy(
        advanced.data(), dScores,
        n * sizeof(float),
        cudaMemcpyDeviceToHost));

    // Isolated GPU Top-K benchmark.
    float topkMs = gpuBenchmark([&]() {
        launchGpuTopK(
            dScores, bufferA, bufferB, n);
    });

    // CPU reference ranking.
    auto reference = cpuTopK(cpu);

    std::vector<int> cpuResult;
    std::vector<int> hybridResult;

    Candidate result[K];

    // CPU end-to-end retrieval.
    double cpuRetrievalMs = wallBenchmark([&]() {

        cpuSearch(
            data.data(), query.data(),
            cpu.data(), n);

        cpuResult = cpuTopK(cpu);

    }, 5);

    // V1: GPU scoring + full score transfer + CPU ranking.
    double hybridMs = wallBenchmark([&]() {

        CHECK(cudaMemcpy(
            dQuery, query.data(), D * sizeof(float),
            cudaMemcpyHostToDevice));

        launchScoring(
            1, dData, dQuery, dScores, n);

        CHECK(cudaGetLastError());

        CHECK(cudaMemcpy(
            warp.data(), dScores,
            n * sizeof(float),
            cudaMemcpyDeviceToHost));

        hybridResult = cpuTopK(warp);

    }, REPEATS);

    // V2: GPU scoring + GPU ranking + compact result transfer.
    double advancedRetrievalMs = wallBenchmark([&]() {

        CHECK(cudaMemcpy(
            dQuery, query.data(), D * sizeof(float),
            cudaMemcpyHostToDevice));

        launchScoring(
            2, dData, dQuery, dScores, n);

        Candidate* finalResult = launchGpuTopK(
            dScores, bufferA, bufferB, n);

        CHECK(cudaGetLastError());

        CHECK(cudaMemcpy(
            result, finalResult,
            K * sizeof(Candidate),
            cudaMemcpyDeviceToHost));

    }, REPEATS);

    // Numerical and ranking validation.
    float naiveError = maxError(cpu, naive);
    float warpError = maxError(cpu, warp);
    float advancedError = maxError(cpu, advanced);

    bool rankingMatch = true;
    bool gpuSelectionMatch = true;

    auto advancedReference = cpuTopK(advanced);

    for (int i = 0; i < K; ++i) {

        if (result[i].id != reference[i])
            rankingMatch = false;

        if (result[i].id != advancedReference[i] ||
            std::abs(result[i].score -
                     advanced[advancedReference[i]]) > 1e-6f)
            gpuSelectionMatch = false;
    }

    bool passed =
        naiveError < 1e-5f &&
        warpError < 1e-5f &&
        advancedError < 1e-5f &&
        reference == cpuTopK(naive) &&
        reference == hybridResult &&
        rankingMatch &&
        gpuSelectionMatch;

    std::cout
        << "\n========== SCORING PERFORMANCE ==========\n";

    std::cout << "CPU scoring:        "
              << cpuMs << " ms\n";

    std::cout << "Naive CUDA:         "
              << naiveMs << " ms\n";

    std::cout << "Warp CUDA V1:       "
              << warpMs << " ms\n";

    std::cout << "Vectorized CUDA V2: "
              << advancedMs << " ms\n";

    std::cout << "V2 scoring speedup: "
              << cpuMs / advancedMs << "x\n";

    std::cout << "V2 vs V1 scoring:   "
              << warpMs / advancedMs << "x\n";

    std::cout << "V2 throughput:      "
              << n / (advancedMs / 1000.0)
              << " vectors/sec\n";

    std::cout
        << "\n========== RETRIEVAL PERFORMANCE ==========\n";

    std::cout << "GPU Top-K selection: "
              << topkMs << " ms\n";

    std::cout << "CPU retrieval:       "
              << cpuRetrievalMs << " ms\n";

    std::cout << "Hybrid retrieval V1: "
              << hybridMs << " ms\n";

    std::cout << "GPU retrieval V2:    "
              << advancedRetrievalMs << " ms\n";

    std::cout << "V2 retrieval speedup: "
              << cpuRetrievalMs / advancedRetrievalMs
              << "x\n";

    std::cout << "V2 vs V1 retrieval:   "
              << hybridMs / advancedRetrievalMs
              << "x\n";

    std::cout
        << "\n========== TRANSFER EFFICIENCY ==========\n";

    std::cout << "V1 result transfer: "
              << (size_t)n * sizeof(float)
              << " bytes\n";

    std::cout << "V2 result transfer: "
              << K * sizeof(Candidate)
              << " bytes\n";

    std::cout << "Transfer reduction: "
              << (double)(n * sizeof(float)) /
                 (K * sizeof(Candidate))
              << "x\n";

    std::cout
        << "\n========== CORRECTNESS ==========\n";

    std::cout << std::scientific;

    std::cout << "Naive max error: "
              << naiveError << "\n";

    std::cout << "Warp max error: "
              << warpError << "\n";

    std::cout << "V2 max error: "
              << advancedError << "\n";

    std::cout << "CPU-GPU Top-K match: "
              << (rankingMatch ? "YES" : "NO") << "\n";

    std::cout << "GPU selection match: "
              << (gpuSelectionMatch ? "YES" : "NO") << "\n";

    std::cout << "Validation: "
              << (passed ? "PASSED" : "FAILED") << "\n";

    std::cout << std::fixed;

    std::cout
        << "\n========== GPU TOP-5 RESULTS ==========\n";

    for (int i = 0; i < K; ++i) {
        std::cout << "Vector " << result[i].id
                  << " | Similarity: "
                  << result[i].score << "\n";
    }

    CHECK(cudaFree(bufferA));
    CHECK(cudaFree(bufferB));
    CHECK(cudaFree(dData));
    CHECK(cudaFree(dQuery));
    CHECK(cudaFree(dScores));

    return passed ? 0 : 1;
}
