#include <cuda_runtime.h>
#include <vector>

__global__ void index_kernel(int* out, int n) {
    int global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index < n) {
        out[global_index] = global_index;
    }
}

std::vector<int> global_thread_indices(int n) {

    if (n<=0){
        return {};
    }
    // 1. allocate device memory for n ints
    size_t bytes = n * sizeof(int);
    int* data = nullptr;
    cudaMalloc((void**)&data, bytes);

    // 2. launch the kernel with enough threads to cover n
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    index_kernel<<<numBlocks, blockSize>>>(data, n);

    // 3. copy the result back to the host and return it
    std::vector<int> out(n);
    cudaMemcpy(out.data(), data, bytes, cudaMemcpyDeviceToHost);

    cudaFree(data);

    return out;
}
