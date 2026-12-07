#include <cuda_runtime.h>

// out[i] = 0.5f * i for i < n. Return 0 on success, or the CUDA error code on failure.
__global__ void kernel(float* out, int n){
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < n) {
        out[i] = 0.5f * i;
    }
}

int fill_half_index(float* out, int n, int threads) {

    if (n==0) return 0;
    // TODO: allocate, launch with `threads` per block, check the launch and the
    size_t bytes = n * sizeof(float);
    float* temp = nullptr;

    cudaError_t err = cudaMalloc(&temp, bytes);
    if (err != cudaSuccess) return (int)err;

    // execution, copy back on success, free on every path
    int threadSize = threads;
    int blockSize = (threads > 0) ? (n + threads - 1) / threads : 1;
    kernel<<<blockSize, threadSize>>>(temp, n);

    err = cudaGetLastError(); // 1. Check Launch Error
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize(); // 2. Check Execution Error
    }

    if (err == cudaSuccess) {
        err = cudaMemcpy(out, temp, bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(temp);
    return (int)err;
}
