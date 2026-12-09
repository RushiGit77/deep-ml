#include <cuda_runtime.h>
#include <cmath>

// Device function for Sigmoid
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Device function for GELU
__device__ float gelu(float x) {
    const float sqrt_2_pi = 0.79788456f;

    float val = sqrt_2_pi * (x + 0.044715f * x * x * x);

    return 0.5f * x * (1.0f + tanhf(val));
}

// Global kernel
__global__ void activation_kernel(
    const float* x,
    float* sig,
    float* gelu_out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sig[i] = sigmoid(x[i]);
        gelu_out[i] = gelu(x[i]);
    }
}

// Host function
void activations(
    const float* x,
    float* sig,
    float* gelu,
    int n
) {
    if (n == 0) return;

    float *dx, *dsig, *dgelu;

    size_t size = n * sizeof(float);

    // Allocate device memory
    cudaMalloc(&dx, size);
    cudaMalloc(&dsig, size);
    cudaMalloc(&dgelu, size);

    // Copy input from host to device
    cudaMemcpy(dx, x, size, cudaMemcpyHostToDevice);

    // Launch kernel
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    activation_kernel<<<blocks, threads>>>(dx, dsig, dgelu, n);

    // Copy outputs from device to host
    cudaMemcpy(sig, dsig, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(gelu, dgelu, size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(dx);
    cudaFree(dsig);
    cudaFree(dgelu);
}