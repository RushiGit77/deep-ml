#include <cuda_runtime.h>
#include <vector>

__global__ void relu_kernel(const float* x, float* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x ;
    if(i<n){
    out[i] = fmaxf(0, x[i]);
}}

std::vector<float> relu(const std::vector<float>& x) {
    float *dout, *din;
    int n = x.size();
    cudaMalloc(&din,n*sizeof(float));
    cudaMalloc(&dout,n*sizeof(float));
    cudaMemcpy(din,x.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    int blocksize = 1024;
    int blocks = (n+blocksize-1)/blocksize;
    relu_kernel<<<blocks,blocksize>>>(din,dout,n);
    std::vector<float>result(n);
    cudaMemcpy(result.data(),dout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(din);
    cudaFree(dout);
    return result;
}
