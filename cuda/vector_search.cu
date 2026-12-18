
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

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << cudaGetErrorString(err) << "\n"; \
        std::exit(1); \
    } \
} while (0)

constexpr int D = 384;
constexpr int K = 5;

// CPU baseline
void cpuSearch(const float* data, const float* query,
               float* scores, int n) {
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        for (int j = 0; j < D; j++)
            sum += data[(size_t)i * D + j] * query[j];
        scores[i] = sum;
    }
}

// Naive CUDA: one thread per vector
__global__ void naiveSearch(
    const float* data, const float* query,
    float* scores, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float sum = 0.0f;

        for (int j = 0; j < D; j++)
            sum += data[(size_t)i * D + j] * query[j];

        scores[i] = sum;
    }
}

// Optimized CUDA:
// One warp per vector, coalesced memory access,
// shared query cache and warp-level reduction.
__global__ void optimizedSearch(
    const float* data, const float* query,
    float* scores, int n) {

    __shared__ float sharedQuery[D];

    for (int j = threadIdx.x; j < D; j += blockDim.x)
        sharedQuery[j] = query[j];

    __syncthreads();

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    int i = blockIdx.x * (blockDim.x / 32) + warp;

    if (i >= n) return;

    float sum = 0.0f;

    for (int j = lane; j < D; j += 32)
        sum += data[(size_t)i * D + j] * sharedQuery[j];

    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
        scores[i] = sum;
}

// Normalize vectors for cosine similarity
void normalize(float* v) {
    float norm = 0.0f;

    for (int j = 0; j < D; j++)
        norm += v[j] * v[j];

    norm = std::sqrt(norm);

    if (norm > 0)
        for (int j = 0; j < D; j++)
            v[j] /= norm;
}

// Exact Top-K selection
std::vector<int> topK(const std::vector<float>& scores) {
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);

    int k = std::min(K, (int)ids.size());

    std::partial_sort(
        ids.begin(), ids.begin() + k, ids.end(),
        [&](int a, int b) {
            if (scores[a] == scores[b]) return a < b;
            return scores[a] > scores[b];
        });

    ids.resize(k);
    return ids;
}

// GPU benchmark with warmup
float benchmarkGPU(
    bool optimized, float* data, float* query,
    float* scores, int n) {

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    const int threads = 256;
    const int repeats = 20;

    auto launch = [&]() {
        if (optimized)
            optimizedSearch<<<(n + 7) / 8, threads>>>(
                data, query, scores, n);
        else
            naiveSearch<<<(n + threads - 1) / threads, threads>>>(
                data, query, scores, n);
    };

    for (int i = 0; i < 5; i++) launch();

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeats; i++) launch();

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return ms / repeats;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 100000;

    if (n < K || n > 10000000) {
        std::cerr << "Invalid dataset size\n";
        return 1;
    }

    size_t bytes = (size_t)n * D * sizeof(float);

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n========================================\n";
    std::cout << " GPU-ACCELERATED VECTOR SEARCH FOR RAG\n";
    std::cout << "========================================\n";

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Vectors: " << n << "\n";
    std::cout << "Dimensions: " << D << "\n";
    std::cout << "Dataset: " << bytes / 1e6 << " MB\n";

    std::vector<float> data((size_t)n * D);
    std::vector<float> query(D);
    std::vector<float> cpu(n), naive(n), optimized(n);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);

    std::cout << "\nGenerating normalized vectors...\n";

    for (float& x : data) x = dist(rng);
    for (float& x : query) x = dist(rng);

    for (int i = 0; i < n; i++)
        normalize(data.data() + (size_t)i * D);

    normalize(query.data());

    // CPU benchmark
    cpuSearch(data.data(), query.data(), cpu.data(), n);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < 5; i++)
        cpuSearch(data.data(), query.data(), cpu.data(), n);

    auto end = std::chrono::steady_clock::now();

    double cpuMs =
        std::chrono::duration<double, std::milli>(
            end - start).count() / 5.0;

    // GPU memory allocation
    float *dData, *dQuery, *dScores;

    CHECK(cudaMalloc(&dData, bytes));
    CHECK(cudaMalloc(&dQuery, D * sizeof(float)));
    CHECK(cudaMalloc(&dScores, n * sizeof(float)));

    CHECK(cudaMemcpy(dData, data.data(), bytes,
                     cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(dQuery, query.data(),
                     D * sizeof(float),
                     cudaMemcpyHostToDevice));

    float naiveMs = benchmarkGPU(
        false, dData, dQuery, dScores, n);

    CHECK(cudaMemcpy(naive.data(), dScores,
                     n * sizeof(float),
                     cudaMemcpyDeviceToHost));

    float optMs = benchmarkGPU(
        true, dData, dQuery, dScores, n);

    CHECK(cudaMemcpy(optimized.data(), dScores,
                     n * sizeof(float),
                     cudaMemcpyDeviceToHost));

    // Correctness validation
    float naiveError = 0;
    float optError = 0;

    for (int i = 0; i < n; i++) {
        naiveError = std::max(
            naiveError, std::abs(cpu[i] - naive[i]));

        optError = std::max(
            optError, std::abs(cpu[i] - optimized[i]));
    }

    auto cpuTop = topK(cpu);
    auto naiveTop = topK(naive);
    auto gpuTop = topK(optimized);

    bool passed = naiveError < 1e-5f &&
                  optError < 1e-5f &&
                  cpuTop == naiveTop &&
                  cpuTop == gpuTop;

    std::cout << "\n========== BENCHMARK RESULTS ==========\n";

    std::cout << "CPU scoring:       " << cpuMs << " ms\n";
    std::cout << "Naive CUDA kernel: " << naiveMs << " ms\n";
    std::cout << "Optimized kernel:  " << optMs << " ms\n";

    std::cout << "\nNaive GPU speedup: "
              << cpuMs / naiveMs << "x\n";

    std::cout << "Optimized GPU speedup: "
              << cpuMs / optMs << "x\n";

    std::cout << "Kernel improvement: "
              << naiveMs / optMs << "x\n";

    std::cout << "GPU throughput: "
              << n / (optMs / 1000.0)
              << " vectors/sec\n";

    std::cout << "\n========== CORRECTNESS ==========\n";

    std::cout << std::scientific;
    std::cout << "Naive max error: " << naiveError << "\n";
    std::cout << "Optimized max error: " << optError << "\n";

    std::cout << "Validation: "
              << (passed ? "PASSED" : "FAILED") << "\n";

    std::cout << std::fixed;
    std::cout << "\n========== TOP-5 RESULTS ==========\n";

    for (int id : gpuTop)
        std::cout << "Vector " << id
                  << " | Similarity: "
                  << optimized[id] << "\n";

    // Warm-index end-to-end retrieval:
    // query upload, GPU scoring, score download, CPU Top-K.
    auto e2eStart = std::chrono::steady_clock::now();

    CHECK(cudaMemcpy(dQuery, query.data(),
                     D * sizeof(float),
                     cudaMemcpyHostToDevice));

    optimizedSearch<<<(n + 7) / 8, 256>>>(
        dData, dQuery, dScores, n);

    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(optimized.data(), dScores,
                     n * sizeof(float),
                     cudaMemcpyDeviceToHost));

    auto finalTop = topK(optimized);

    auto e2eEnd = std::chrono::steady_clock::now();

    double e2eMs =
        std::chrono::duration<double, std::milli>(
            e2eEnd - e2eStart).count();

    std::cout << "\nEnd-to-end GPU retrieval: "
              << e2eMs << " ms\n";

    std::cout << "Retrieved results: "
              << finalTop.size() << "\n";

    CHECK(cudaFree(dData));
    CHECK(cudaFree(dQuery));
    CHECK(cudaFree(dScores));

    return passed ? 0 : 1;
}
