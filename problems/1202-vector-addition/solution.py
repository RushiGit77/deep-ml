#include <cuda_runtime.h>
#include <vector>

__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int  i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)
    c[i] = a[i] + b[i];
    // c[i] = a[i] + b[i], guarded by i < n
}

std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b) {
    if(a.size()!=0){
    // allocate a, b, c on the device; copy a and b over (Host -> Device);
    float  *dc ;
    float *da,*db;
    int n = a.size();
    cudaMalloc(&da, n * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&dc, n * sizeof(float));
    std::vector<float> c(n);
    cudaMemcpy(da,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(db,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice);
    // launch the kernel; copy c back; free memory
    int blocksize = 1024;
    int blocks =((n + blocksize - 1) / blocksize);
    add_kernel<<<blocks,blocksize>>>(da,db,dc,n);
    cudaMemcpy(c.data(),dc,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return c;}
    else{
        return {};
    }
}
