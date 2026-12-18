
#include <iostream>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " \
                  << cudaGetErrorString(err) << std::endl; \
        return 1; \
    } \
} while (0)

__global__ void testKernel(int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = idx * idx;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "\n===== GPU DEVICE INFORMATION =====\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute Capability: "
              << prop.major << "." << prop.minor << "\n";
    std::cout << "VRAM (GiB): "
              << prop.totalGlobalMem / (1024.0 * 1024 * 1024)
              << "\n";
    std::cout << "Streaming Multiprocessors: "
              << prop.multiProcessorCount << "\n";
    std::cout << "Warp Size: " << prop.warpSize << "\n";
    std::cout << "Max Threads Per Block: "
              << prop.maxThreadsPerBlock << "\n";

    const int N = 256;
    int hostOutput[N];
    int* deviceOutput = nullptr;

    CUDA_CHECK(cudaMalloc(&deviceOutput, N * sizeof(int)));

    testKernel<<<1, N>>>(deviceOutput);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        hostOutput,
        deviceOutput,
        N * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    bool passed = true;

    for (int i = 0; i < N; i++) {
        if (hostOutput[i] != i * i) {
            passed = false;
            break;
        }
    }

    CUDA_CHECK(cudaFree(deviceOutput));

    std::cout << "\n===== VALIDATION RESULTS =====\n";
    std::cout << "Parallel Threads: " << N << "\n";
    std::cout << "Correctness: "
              << (passed ? "PASSED" : "FAILED") << "\n";
    std::cout << "CUDA Execution: "
              << (passed ? "SUCCESS" : "FAILED") << "\n";

    return passed ? 0 : 1;
}
