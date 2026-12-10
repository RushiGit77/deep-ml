#include <cuda_runtime.h>
#include <vector>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int col = blockDim.x*blockIdx.x + threadIdx.x;
    int row = blockDim.y*blockIdx.y + threadIdx.y;
    if(row<M && col<N){
        float sum = 0.0f ;
        for(int k = 0 ; k<K; k++){
            sum+=A[row*K+k]*B[k*N+col];
        }
        C[row*N+col ]= sum;
    }
    // thread (row, col): if row<M && col<N, C[row*N+col] = sum_k A[row*K+k]*B[k*N+col]
}

std::vector<float> matmul(
    const std::vector<std::vector<float>>& A,
    const std::vector<std::vector<float>>& B
) {

    if (A.empty()) {
        return {};
    }

    int M = A.size();
    int K = A[0].size();
    int N = B[0].size();

    std::vector<float> result(M * N);

    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    // Flatten A and B into 1D vectors
    std::vector<float> h_A;
    std::vector<float> h_B;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            h_A.push_back(A[i][j]);
        }
    }

    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            h_B.push_back(B[i][j]);
        }
    }

    // Copy inputs to GPU
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice);

    // 2D grid and block
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);

    // Launch kernel
    matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, M, K, N);

    // Copy result back
    cudaMemcpy(result.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Free GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return result;
}
