#include <cuda_runtime.h>
#include <vector>

__global__ void relu_kernel(const float* x, float* out, int n) {
    // out[i] = max(0, x[i])
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < n){
        out[i] = fmax(0.0f, x[i]);
    }
}

std::vector<float> relu(const std::vector<float>& x) {
    int n = x.size();
    float *d_x = nullptr, *d_out = nullptr;

    int bytes = n * sizeof(float);

    cudaError_t err = cudaMalloc(&d_x, bytes);
    if (err != cudaSuccess) { return {}; }

    err = cudaMalloc(&d_out, bytes);
    if (err != cudaSuccess) { return {}; }

    cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice);
    err = cudaGetLastError();
    if (err != cudaSuccess) { return {}; }

    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;
    
    std::vector<float> out(n);
    relu_kernel<<<blockSize, threadSize>>>(d_x, d_out, n);

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_x);
        return {};
    }

    cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_out);
    return out;
}
