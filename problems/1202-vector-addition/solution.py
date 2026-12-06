#include <cuda_runtime.h>
#include <vector>

__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    // c[i] = a[i] + b[i], guarded by i < n
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n){
        c[i] = a[i] + b[i];
    }
}

std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b) {
    // allocate a, b, c on the device; copy a and b over (Host -> Device);
    int n = std::size(a);
    size_t bytes = n * sizeof(float);

    if (n <= 0) {
        return {};
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);

    // launch the kernel; copy c back; free memory
    int numThreads = 256;
    int blockSize = (n + numThreads - 1) / numThreads;

    add_kernel<<<blockSize, numThreads>>>(d_a, d_b, d_c, n);

    std::vector<float> c(n);
    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return c;
}
