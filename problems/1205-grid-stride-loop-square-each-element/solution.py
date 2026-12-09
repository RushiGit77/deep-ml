#include <cuda_runtime.h>
#include <vector>

__global__ void square_kernel(const float* x, float* out, int n) {
    // Use a grid-stride loop:
    //   for (int i = start; i < n; i += stride) out[i] = x[i] * x[i];
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for(int i=id;  i<n; i+=stride){
        out[i]=x[i]*x[i];
    }
}

std::vector<float> square(const std::vector<float>& x) {
    float *din , *dout;
    int n = x.size();
    if(n == 0) return {};
    cudaMalloc(&din,n*sizeof(float));
    cudaMalloc(&dout,n*sizeof(float));
    cudaMemcpy(din,x.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    int blocksize = 4;
    int blocks = 2;
    square_kernel<<<2,4>>>(din,dout,n);
    std::vector<float>result(n);
    cudaMemcpy(result.data(),dout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(din);
    cudaFree(dout);
    return result;
}
