#include <cuda_runtime.h>

__global__ void error(int n, float *a) {
    int id = blockDim.x * blockIdx.x + threadIdx.x;

    if (id < n) {
        a[id] = 0.5f * id;
    }
}

int fill_half_index(float* out, int n, int threads) {

    if (n == 0) {
        return 0;
    }
    if (threads <= 0) {
    return (int)cudaErrorInvalidConfiguration;
}

    float *dout;

    cudaError_t err = cudaMalloc(&dout, n * sizeof(float));

    if (err != cudaSuccess) {
        return (int)err;
    }

    int blocks = (n + threads - 1) / threads;

    error<<<blocks, threads>>>(n, dout);

    err = cudaGetLastError();

    if (err != cudaSuccess) {
        cudaFree(dout);
        return (int)err;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        cudaFree(dout);
        return (int)err;
    }

    err = cudaMemcpy(out, dout, n * sizeof(float), cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        cudaFree(dout);
        return (int)err;
    }

    cudaFree(dout);

    return 0;
}
