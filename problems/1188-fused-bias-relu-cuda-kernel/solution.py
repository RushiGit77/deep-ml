#include <cuda_runtime.h>

__global__ void kernel(const float* input, const float* bias, float* output, int rows, int cols) {
    // TODO
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int n = rows * cols;

    if (tid < n) {

        int c = tid % cols;

        float val = input[tid] + bias[c];

        output[tid] = (val > 0.0f) ? val : 0.0f;
}}

void solve(const float* input, const float* bias, float* output, int rows, int cols) {
    // TODO: allocate device memory, copy in, launch kernel, copy out, free
    float * din ,*dbias, *dout;
    int n = rows*cols;

    cudaMalloc(&din,n*sizeof(float));
    cudaMalloc(&dbias,cols*sizeof(float));
    cudaMalloc(&dout,n*sizeof(float));

    cudaMemcpy(din,input,n*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dbias,bias,cols*sizeof(float),cudaMemcpyHostToDevice);

    int blocksize = 1024;
    int block = (n+blocksize-1)/blocksize;

    kernel<<<block,blocksize>>>(din,dbias,dout,rows,cols);
    cudaMemcpy(output,dout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(din);
    cudaFree(dbias);
    cudaFree(dout);
}