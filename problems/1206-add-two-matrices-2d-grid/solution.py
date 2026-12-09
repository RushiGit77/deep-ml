#include <cuda_runtime.h>
#include <vector>

__global__ void matadd_kernel(const float* A, const float* B, float* C, int rows, int cols) {
    // Compute (row, col) from the 2D thread index; guard row<rows && col<cols;
    int col  = blockDim.x*blockIdx.x+threadIdx.x;
    int row = blockDim.y*blockIdx.y+threadIdx.y;
    if(row<rows && col<cols){
        C[row*cols + col] = A[row*cols + col] + B[row*cols + col];
    }
}

std::vector<float> matrix_add(const std::vector<std::vector<float>>& A,
                              const std::vector<std::vector<float>>& B) {
    int rows = A.size();
    if(rows == 0) {
    return {};
}
    int cols = A[0].size();
    int n = rows*cols;
    // flatten A and B to row-major 1D, run the kernel, return C flattened
    std::vector<float>flatA;
    std::vector<float>flatB;
    std::vector<float>flatC(n);
    for(int i = 0 ; i < rows ; i++){
        for(int j = 0 ; j < cols ; j++){
            flatA.push_back(A[i][j]);
            flatB.push_back(B[i][j]);
        }
    }
    float *dAin, *dBin , *dout;
    cudaMalloc(&dAin,n*sizeof(float));
    cudaMalloc(&dBin,n*sizeof(float));
    cudaMalloc(&dout,n*sizeof(float));

    cudaMemcpy(dAin,flatA.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dBin,flatB.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    dim3 block(16, 16);

    dim3 grid(
        (cols + 15) / 16,
        (rows + 15) / 16
    );
    matadd_kernel<<<grid,block>>>(dAin,dBin,dout,rows,cols);
    cudaMemcpy(flatC.data(),dout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(dAin);
    cudaFree(dBin);
    cudaFree(dout);
    return flatC;
}

