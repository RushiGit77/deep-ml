#include <cuda_runtime.h>
#include <vector>

__global__ void sum_kernel(const float* x, float* out, int n) {
    // 1. load x[tid] (or 0) into __shared__ memory, then __syncthreads()
    __shared__ float arr[256];
    int tid = threadIdx.x;
    // 1. Load global memory into shared memory
    if (tid < n)
        arr[tid] = x[tid];
    else
        arr[tid] = 0.0f;
     __syncthreads();
    // 2. tree-reduce: for (s = blockDim.x/2; s > 0; s >>= 1) add sdata[tid+s]
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {

        if (tid < s) {
            arr[tid] += arr[tid + s];
        }

        __syncthreads();
    }
    // 3. thread 0 writes out[0]
    if (tid == 0) {
        out[0] = arr[0];
    }
}

float array_sum(const std::vector<float>& x) {
    int n = x.size();
 float *din, *dout;
 float out;

    // Allocate GPU memory
    cudaMalloc(&din, n * sizeof(float));
    cudaMalloc(&dout, sizeof(float));

    // Copy input to GPU
    cudaMemcpy(din, x.data(), n * sizeof(float),
               cudaMemcpyHostToDevice);

    // Launch one block with 256 threads
    sum_kernel<<<1, 256>>>(din, dout, n);

    // Copy final sum back to CPU
    cudaMemcpy(&out, dout, sizeof(float),
               cudaMemcpyDeviceToHost);

    // Free GPU memory
    cudaFree(din);
    cudaFree(dout);
    return out;
}
