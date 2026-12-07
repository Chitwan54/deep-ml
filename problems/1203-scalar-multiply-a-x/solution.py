#include <cuda_runtime.h>
#include <vector>

__global__ void scale_kernel(const float* x, float a, float* y, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < n) {
        y[i] = a * x[i];
    }
}

std::vector<float> scalar_multiply(const std::vector<float>& x, float a) {
    // 1. Copy x to Device
    int n = x.size();

    if (n<=0) return {};

    float* d_x = nullptr, *d_y = nullptr;
    size_t bytes = n * sizeof(float);
    cudaError_t err = cudaMalloc(&d_x, bytes);
    if (err != cudaSuccess) return {};
    err = cudaMalloc(&d_y, bytes);
    if (err != cudaSuccess){
        cudaFree(d_x);
        return {};
    }

    cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice);

    // 2. Launch the Kernel 
    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;

    scale_kernel<<<blockSize, threadSize>>>(d_x, a, d_y, n);
    err = cudaGetLastError(); // 2.1 Check the launch error 
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize(); // 2.2 Check the execution error 
    }

    // 3. Copy the output back to host
    std::vector<float> y(n);
    if (err == cudaSuccess){ 
        cudaMemcpy(y.data(), d_y, bytes, cudaMemcpyDeviceToHost);
    }

    // 4. Free the memory
    cudaFree(d_x);
    cudaFree(d_y);
    
    return y;
}
