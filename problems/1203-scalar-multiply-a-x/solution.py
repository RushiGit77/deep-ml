#include <cuda_runtime.h>
#include <vector>

__global__ void scale_kernel(const float* x, float a, float* y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x ;
    if(i<n)
    y[i] = a * x[i];
}

std::vector<float> scalar_multiply(const std::vector<float>& x, float a) {
    float *hin,*hout ;
    int n = x.size();
    cudaMalloc(&hin,n*sizeof(float));
    cudaMalloc(&hout,n*sizeof(float));
    cudaMemcpy(hin,x.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    int blocksize = 1024;
    int blocks = (n + blocksize - 1) / blocksize;
    scale_kernel<<<blocks,blocksize>>>(hin,a,hout,n);
    std::vector<float>result(n);
    cudaMemcpy(result.data(),hout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(hin);
    cudaFree(hout);
    return result;
}
