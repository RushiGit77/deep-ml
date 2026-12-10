#include <cuda_runtime.h>
__global__ void dot_prod(float *a  , float *b ,float*out,int M,int N )
    {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < M) {

        float sum = 0.0f;

        for (int i = 0; i < N; i++) {
            sum += a[tid * N + i] * b[i];
        }

        out[tid] = sum;
    }
}
// y = A x with A row-major (M x N); host pointers. One thread per row.
void matvec(const float* A, const float* x, float* y, int M, int N) {
    // TODO
    float *da,*dx,*dy;
    cudaMalloc(&da,N*M*sizeof(float));
    cudaMalloc(&dx,N*sizeof(float));
    cudaMalloc(&dy,M*sizeof(float));

    cudaMemcpy(da,A,N*M*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dx,x,N*sizeof(float),cudaMemcpyHostToDevice);

    int n = N*M;
    int blocksize = 256;
    int block = (M + blocksize - 1) / blocksize;
    dot_prod<<<block,blocksize>>>(da,dx,dy,M,N);

    cudaMemcpy(y,dy,M*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(da);
    cudaFree(dx);
    cudaFree(dy);

}
