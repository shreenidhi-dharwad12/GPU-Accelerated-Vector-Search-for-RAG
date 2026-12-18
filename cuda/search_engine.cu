
#include <cuda_runtime.h>
#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

#define API extern "C" __declspec(dllexport)
#define D 384

#define CHECK(call) \
    if ((call) != cudaSuccess) return -1

static float* dData = nullptr;
static float* dQuery = nullptr;
static float* dScores = nullptr;
static std::vector<float> hData;
static int count = 0;

__global__ void naiveKernel(
    const float* data, const float* query,
    float* scores, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float sum = 0;

        for (int j = 0; j < D; j++)
            sum += data[(size_t)i * D + j] * query[j];

        scores[i] = sum;
    }
}

__global__ void optimizedKernel(
    const float* data, const float* query,
    float* scores, int n) {

    __shared__ float q[D];

    for (int j = threadIdx.x; j < D; j += blockDim.x)
        q[j] = query[j];

    __syncthreads();

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int i = blockIdx.x * (blockDim.x / 32) + warp;

    if (i >= n) return;

    float sum = 0;

    for (int j = lane; j < D; j += 32)
        sum += data[(size_t)i * D + j] * q[j];

    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
        scores[i] = sum;
}

API void release_index() {
    if (dData) cudaFree(dData);
    if (dQuery) cudaFree(dQuery);
    if (dScores) cudaFree(dScores);

    dData = nullptr;
    dQuery = nullptr;
    dScores = nullptr;

    hData.clear();
    count = 0;
}

API int build_index(const float* data, int n) {
    if (!data || n <= 0) return -2;

    release_index();

    size_t bytes = (size_t)n * D * sizeof(float);

    hData.assign(data, data + (size_t)n * D);

    if (cudaMalloc(&dData, bytes) != cudaSuccess ||
        cudaMalloc(&dQuery, D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dScores, n * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(dData, data, bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        release_index();
        return -1;
    }

    count = n;
    return 0;
}

API int search_index(
    const float* query,
    float* cpuScores,
    float* naiveScores,
    float* gpuScores,
    float* timings) {

    if (count <= 0 || !query || !cpuScores ||
        !naiveScores || !gpuScores || !timings)
        return -2;

    using Clock = std::chrono::steady_clock;

    auto start = Clock::now();

    for (int i = 0; i < count; i++) {
        float sum = 0;

        for (int j = 0; j < D; j++)
            sum += hData[(size_t)i * D + j] * query[j];

        cpuScores[i] = sum;
    }

    timings[0] =
        std::chrono::duration<float, std::milli>(
            Clock::now() - start).count();

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));

    if (cudaEventCreate(&b) != cudaSuccess) {
        cudaEventDestroy(a);
        return -1;
    }

    auto run = [&]() -> int {
        auto transferStart = Clock::now();

        CHECK(cudaMemcpy(
            dQuery, query, D * sizeof(float),
            cudaMemcpyHostToDevice));

        timings[3] =
            std::chrono::duration<float, std::milli>(
                Clock::now() - transferStart).count();

        // Naive GPU scoring
        CHECK(cudaEventRecord(a));

        naiveKernel<<<(count + 255) / 256, 256>>>(
            dData, dQuery, dScores, count);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&timings[1], a, b));

        CHECK(cudaMemcpy(
            naiveScores, dScores,
            count * sizeof(float),
            cudaMemcpyDeviceToHost));

        // Optimized GPU scoring
        CHECK(cudaEventRecord(a));

        optimizedKernel<<<(count + 7) / 8, 256>>>(
            dData, dQuery, dScores, count);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&timings[2], a, b));

        auto downloadStart = Clock::now();

        CHECK(cudaMemcpy(
            gpuScores, dScores,
            count * sizeof(float),
            cudaMemcpyDeviceToHost));

        timings[4] =
            std::chrono::duration<float, std::milli>(
                Clock::now() - downloadStart).count();

        return 0;
    };

    int result = run();

    cudaEventDestroy(a);
    cudaEventDestroy(b);

    return result;
}
