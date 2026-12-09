#include <cuda_runtime.h>
#include <vector>

__global__ void matadd_kernel(const float* A, const float* B, float* C, int rows, int cols) {
    // Compute (row, col) from the 2D thread index; guard row<rows && col<cols;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    if (row < rows && col < cols) {
        int r = row * cols + col;
        C[r] = A[r] + B[r];
    }
    // C[row*cols + col] = A[row*cols + col] + B[row*cols + col];
}

std::vector<float> matrix_add(const std::vector<std::vector<float>>& A,
                              const std::vector<std::vector<float>>& B) {
    // flatten A and B to row-major 1D, run the kernel, return C flattened
    // A -> (r_A, c_A)
    int r_A = A.size();
    int c_A = A[0].size();
    std::vector<float> A_flatten(r_A * c_A); 
    size_t bytes_A = r_A * c_A * sizeof(float);
    float *d_A_flatten = nullptr, *d_B_flatten = nullptr, *d_C_flatten = nullptr;

    for (int i = 0 ; i < r_A ; i++) {
        for (int j = 0 ; j < c_A ; j++) {
            int index = i * c_A + j;
            A_flatten[index] = A[i][j];
        }
    }

    // B -> (r_B, c_B)
    int r_B = B.size();
    int c_B = B[0].size();
    size_t bytes_B = r_B * c_B * sizeof(float);
    std::vector<float> B_flatten(r_B * c_B); 

    for (int i = 0 ; i < r_B ; i++) {
        for (int j = 0 ; j < c_B ; j++) {
            int index = i * c_B + j;
            B_flatten[index] = B[i][j];
        }
    }

    // Allocate Memory to GPU
    cudaError_t err = cudaMalloc(&d_A_flatten,bytes_A);
    if (err != cudaSuccess) return {};
    err = cudaMalloc(&d_B_flatten, bytes_B);
    if (err != cudaSuccess) return {};
    err = cudaMalloc(&d_C_flatten, bytes_B);
    if (err != cudaSuccess) return {};

    // Copy A and B to CPU 
    err = cudaMemcpy(d_A_flatten, A_flatten.data(), bytes_A, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_A_flatten);
        cudaFree(d_B_flatten);
        cudaFree(d_C_flatten);
        return {};
    }
    err = cudaMemcpy(d_B_flatten, B_flatten.data(), bytes_B, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_A_flatten);
        cudaFree(d_B_flatten);
        cudaFree(d_C_flatten);
        return {};
    }

    // Call the matadd_kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((c_A + blockSize.x - 1) / blockSize.x,
              (r_A + blockSize.y - 1) / blockSize.y);
    matadd_kernel<<<gridSize, blockSize>>>(d_A_flatten, d_B_flatten, d_C_flatten, A.size(), A[0].size());

    // Check errors, if any 
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            cudaFree(d_A_flatten);
            cudaFree(d_B_flatten);
            cudaFree(d_C_flatten);
            return {};
        }
    }
    else {
        cudaFree(d_A_flatten);
        cudaFree(d_B_flatten);
        cudaFree(d_C_flatten);
        return {};
    }

    // Copy the output back to host memory
    std::vector<float> C(A.size() * A[0].size());
    cudaMemcpy(C.data(), d_C_flatten, bytes_A, cudaMemcpyDeviceToHost);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_A_flatten);
        cudaFree(d_B_flatten);
        cudaFree(d_C_flatten);
        return {};
    }

    // free the cuda Memory
    cudaFree(d_A_flatten);
    cudaFree(d_B_flatten);
    cudaFree(d_C_flatten);

    return C;
}
