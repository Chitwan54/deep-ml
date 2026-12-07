#include <cuda_runtime.h>
#include <math.h>

// sig[i] = sigmoid(x[i]), gelu[i] = GELU(x[i]) (tanh approximation); host pointers.
__device__ float sigmoid(float x) {
        float result = 1 / (1 + expf(-x));
        return result;
    }

__device__ float GELU(float x) {
    // Precompute sqrt(2 / pi) ≈ 0.7978845608028654
    constexpr double SQRT_2_OVER_PI = 0.79788456080286535588;
    constexpr double COEFF = 0.044715;

    // Using x * x * x is much faster than std::pow(x, 3)
    double inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    return 0.5 * x * (1.0 + tanhf(inner));
}

__global__ void activation_gpu(float* x, float* sig, float* gelu, int n) {
    // 1. Calculate the global index
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    // 2. Write if i exceeds the bounds
    if (i < n) {
        sig[i] = sigmoid(x[i]);
        gelu[i] = GELU(x[i]);
    }
}

void activations(const float* x, float* sig, float* gelu, int n) {
    // TODO: two __device__ helpers, one kernel, host memory management
    size_t bytes = n * sizeof(float);
    float *d_x = nullptr, *d_sig = nullptr, *d_gelu = nullptr;

    //1. Allocate Memory to GPU 
    cudaError_t err = cudaMalloc(&d_x, bytes);
    if (err != cudaSuccess) return ;
    err = cudaMalloc(&d_sig, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        return;
    }
    err = cudaMalloc(&d_gelu, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_sig);
        return;
    }
    // 2. Copy the memory to GPU 
    err = cudaMemcpy(d_x, x, bytes, cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_sig);
        cudaFree(d_gelu);
        return;
    }

    // 3. Call the kernel
    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;
    activation_gpu<<<blockSize, threadSize>>>(d_x, d_sig, d_gelu, n);

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_sig);
        cudaFree(d_gelu);
        return;
    }

    // 4. Copy the output back to CPU (host) memory
    err = cudaMemcpy(sig, d_sig, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_sig);
        cudaFree(d_gelu);
        return;
    }
    err = cudaMemcpy(gelu, d_gelu, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_sig);
        cudaFree(d_gelu);
        return;
    }

    // 5. Free the GPU memory
    cudaFree(d_x);
    cudaFree(d_sig);
    cudaFree(d_gelu);

    return;

}
