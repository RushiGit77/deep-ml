#include <cuda_runtime.h>
#include <vector>

__global__ void dot_kernel(const float* a, const float* b, float* out, int n) {
    __shared__ float arr[256];
    int tid = threadIdx.x;
    if(tid<n){
    arr[tid]=a[tid]*b[tid];}
     else
        arr[tid] = 0.0f;
    __syncthreads();
    // load a[tid]*b[tid] (or 0) into shared memory, then tree-reduce and write out[0]
    for(int s = blockDim.x/2;s>0;s>>=1){
        if(tid<s){
            arr[tid]+=arr[tid+s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = arr[0];
    }
}

float dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    float *da,*db,*dout;
    int n = a.size();
    if (n == 0 || a.size() != b.size())
        return 0.0f;
    float out;
    cudaMalloc(&da, n * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&dout, sizeof(float));
    cudaMemcpy(da,a.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(db,b.data(),n*sizeof(float),cudaMemcpyHostToDevice);
    dot_kernel<<<1,256>>>(da,db,dout,n);
    cudaMemcpy(&out,dout,sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);
    return out;
}
