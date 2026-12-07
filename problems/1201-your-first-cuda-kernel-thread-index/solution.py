#include <cuda_runtime.h>
#include <vector>

__global__ void index_kernel(int* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x ;
    if(i<n){
        out[i]=i;
    }
    // Compute this thread's global index and, if it is < n, write it to out.
}

std::vector<int> global_thread_indices(int n) {
    if(n>0){
    // 1. allocate device memory for n ints
    int *cvector,*hvector;
    cvector = (int*)malloc(n * sizeof(int));
    cudaMalloc(&hvector,n*sizeof(int));
    // 2. launch the kernel with enough threads to cover n
    int blocksize = 1024;
    int blocks = (n + blocksize - 1) / blocksize;
    index_kernel<<<blocks,blocksize>>>(hvector,n);
    // 3. copy the result back to the host and return it
    cudaMemcpy(cvector,hvector,n*sizeof(int),cudaMemcpyDeviceToHost);
    std::vector<int> result(cvector, cvector + n);
    free(cvector);
    return result;
    }
    else{
        return {};
    }
}
