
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


 
// =============================================
// ADVANCED CUDA V2: GPU-RESIDENT TOP-K RETRIEVAL
// =============================================

#include <cfloat>
#include <climits>

constexpr int V2_THREADS = 256;
constexpr int V2_TILE = 1024;
constexpr int V2_MAX_K = 20;

struct V2Candidate {
    float score;
    int id;
};

static_assert(sizeof(V2Candidate) == 8,
              "Unexpected candidate size");

__host__ __device__
bool v2Better(V2Candidate a, V2Candidate b) {
    return a.score > b.score ||
           (a.score == b.score && a.id < b.id);
}

// Vectorized 128-bit memory access.
__global__ void vectorizedKernel(
    const float4* data,
    const float4* query,
    float* scores,
    int n) {

    __shared__ float4 q[D / 4];

    for (int j = threadIdx.x;
         j < D / 4; j += blockDim.x)
        q[j] = query[j];

    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x / 32;

    int i = blockIdx.x * (blockDim.x / 32) + warp;

    if (i >= n) return;

    const float4* row =
        data + (size_t)i * (D / 4);

    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    float sw = 0.0f;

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

__device__ V2Candidate v2BlockMaximum(
    V2Candidate value,
    V2Candidate* shared) {

    int tid = threadIdx.x;

    shared[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {

            V2Candidate other =
                shared[tid + stride];

            if (v2Better(other, shared[tid]))
                shared[tid] = other;
        }

        __syncthreads();
    }

    V2Candidate result = shared[0];

    __syncthreads();

    return result;
}

// Exact local Top-K for each score tile.
__global__ void v2LocalTopK(
    const float* scores,
    V2Candidate* output,
    int n,
    int k) {

    __shared__ V2Candidate shared[V2_THREADS];
    __shared__ int selected[V2_MAX_K];

    int tid = threadIdx.x;

    int begin = blockIdx.x * V2_TILE;
    int end = min(begin + V2_TILE, n);

    for (int rank = 0; rank < k; ++rank) {

        V2Candidate best{-FLT_MAX, INT_MAX};

        for (int i = begin + tid;
             i < end; i += blockDim.x) {

            bool excluded = false;

            for (int j = 0; j < rank; ++j)
                if (selected[j] == i)
                    excluded = true;

            if (!excluded) {

                V2Candidate candidate{scores[i], i};

                if (v2Better(candidate, best))
                    best = candidate;
            }
        }

        V2Candidate winner =
            v2BlockMaximum(best, shared);

        if (tid == 0) {

            selected[rank] = winner.id;

            output[blockIdx.x * k + rank] =
                winner;
        }

        __syncthreads();
    }
}

// Hierarchical merge of candidate lists.
__global__ void v2MergeTopK(
    const V2Candidate* input,
    V2Candidate* output,
    int total,
    int k) {

    __shared__ V2Candidate shared[V2_THREADS];
    __shared__ int selected[V2_MAX_K];

    int tid = threadIdx.x;

    int begin = blockIdx.x * V2_TILE;
    int end = min(begin + V2_TILE, total);

    for (int rank = 0; rank < k; ++rank) {

        V2Candidate best{-FLT_MAX, INT_MAX};

        for (int i = begin + tid;
             i < end; i += blockDim.x) {

            V2Candidate candidate = input[i];

            if (candidate.id == INT_MAX)
                continue;

            bool excluded = false;

            for (int j = 0; j < rank; ++j)
                if (selected[j] == candidate.id)
                    excluded = true;

            if (!excluded &&
                v2Better(candidate, best))
                best = candidate;
        }

        V2Candidate winner =
            v2BlockMaximum(best, shared);

        if (tid == 0) {

            selected[rank] = winner.id;

            output[blockIdx.x * k + rank] =
                winner;
        }

        __syncthreads();
    }
}

static V2Candidate* v2BufferA = nullptr;
static V2Candidate* v2BufferB = nullptr;
static size_t v2Capacity = 0;

static cudaEvent_t v2Start = nullptr;
static cudaEvent_t v2Stop = nullptr;

API void release_v2_workspace() {

    if (v2BufferA) cudaFree(v2BufferA);
    if (v2BufferB) cudaFree(v2BufferB);

    if (v2Start) cudaEventDestroy(v2Start);
    if (v2Stop) cudaEventDestroy(v2Stop);

    v2BufferA = nullptr;
    v2BufferB = nullptr;
    v2Start = nullptr;
    v2Stop = nullptr;
    v2Capacity = 0;
}

API int prepare_v2_workspace() {

    if (count <= 0)
        return -2;

    size_t required =
        (size_t)((count + V2_TILE - 1) / V2_TILE)
        * V2_MAX_K;

    if (v2Capacity >= required &&
        v2BufferA && v2BufferB &&
        v2Start && v2Stop)
        return 0;

    release_v2_workspace();

    size_t bytes =
        required * sizeof(V2Candidate);

    if (cudaMalloc(&v2BufferA, bytes) != cudaSuccess ||
        cudaMalloc(&v2BufferB, bytes) != cudaSuccess ||
        cudaEventCreate(&v2Start) != cudaSuccess ||
        cudaEventCreate(&v2Stop) != cudaSuccess) {

        release_v2_workspace();
        return -1;
    }

    v2Capacity = required;

    return 0;
}

// Returns only K IDs and K similarity scores.
//
// timings:
// 0 = vectorized scoring
// 1 = GPU Top-K
// 2 = query upload
// 3 = result download
// 4 = total retrieval wall time

API int search_topk_v2(
    const float* query,
    int k,
    int* ids,
    float* scores,
    float* timings) {

    if (count <= 0 || !query || !ids ||
        !scores || !timings ||
        k < 1 || k > V2_MAX_K || k > count)
        return -2;

    if (prepare_v2_workspace() != 0)
        return -1;

    using Clock = std::chrono::steady_clock;

    auto totalStart = Clock::now();
    auto uploadStart = Clock::now();

    CHECK(cudaMemcpy(
        dQuery, query, D * sizeof(float),
        cudaMemcpyHostToDevice));

    timings[2] =
        std::chrono::duration<float, std::milli>(
            Clock::now() - uploadStart).count();

    // Vectorized CUDA scoring.
    CHECK(cudaEventRecord(v2Start));

    vectorizedKernel<<<(count + 7) / 8, 256>>>(
        reinterpret_cast<float4*>(dData),
        reinterpret_cast<float4*>(dQuery),
        dScores,
        count);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(v2Stop));
    CHECK(cudaEventSynchronize(v2Stop));

    CHECK(cudaEventElapsedTime(
        &timings[0], v2Start, v2Stop));

    // GPU-resident Top-K.
    CHECK(cudaEventRecord(v2Start));

    int blocks =
        (count + V2_TILE - 1) / V2_TILE;

    v2LocalTopK<<<blocks, V2_THREADS>>>(
        dScores, v2BufferA, count, k);

    CHECK(cudaGetLastError());

    V2Candidate* current = v2BufferA;
    V2Candidate* next = v2BufferB;

    int total = blocks * k;

    while (total > k) {

        blocks =
            (total + V2_TILE - 1) / V2_TILE;

        v2MergeTopK<<<blocks, V2_THREADS>>>(
            current, next, total, k);

        CHECK(cudaGetLastError());

        total = blocks * k;

        std::swap(current, next);
    }

    CHECK(cudaEventRecord(v2Stop));
    CHECK(cudaEventSynchronize(v2Stop));

    CHECK(cudaEventElapsedTime(
        &timings[1], v2Start, v2Stop));

    // Compact result transfer.
    V2Candidate result[V2_MAX_K];

    auto downloadStart = Clock::now();

    CHECK(cudaMemcpy(
        result, current,
        k * sizeof(V2Candidate),
        cudaMemcpyDeviceToHost));

    timings[3] =
        std::chrono::duration<float, std::milli>(
            Clock::now() - downloadStart).count();

    for (int i = 0; i < k; ++i) {

        ids[i] = result[i].id;
        scores[i] = result[i].score;
    }

    timings[4] =
        std::chrono::duration<float, std::milli>(
            Clock::now() - totalStart).count();

    return 0;
}

