#include <cuda_runtime.h>
#include <vector>

__global__ void square_kernel(const float* x, float* out, int n) {
    // Use a grid-stride loop:
    //   for (int i = start; i < n; i += stride) out[i] = x[i] * x[i];
    int start = threadIdx.x + blockDim.x * blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = start; i < n; i += stride) {
        out[i] = x[i] * x[i];
    }
}

std::vector<float> square(const std::vector<float>& x) {
    
    int n = x.size();

    if (n<=0) return {};

    size_t bytes = n * sizeof(float);

    // 1. Allocate Memory in GPU
    float *d_x = nullptr, *out = nullptr;

    cudaError_t err = cudaMalloc(&d_x, bytes);
    if (err != cudaSuccess) return {};
    err = cudaMalloc(&out, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        return {};
    }

    // 2. Copy x from CPU to GPU in d_x
    err = cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(out);
        return {};
    }

    // 3. Launch the square_kernel
    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;
    square_kernel<<<blockSize, threadSize>>>(d_x, out, n);

    // 4. Check errors 
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            cudaFree(d_x);
            cudaFree(out);
            return {};
        }
    }

    // 5. Copy the output back to memory
    std::vector<float> d_out(n);
    cudaMemcpy(d_out.data(), out, bytes, cudaMemcpyDeviceToHost);
    
    err = cudaGetLastError();

    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(out);
        return {};
    }
    cudaFree(d_x);
    cudaFree(out);

    return d_out;
}
