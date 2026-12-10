#include <cuda_runtime.h>

// out = 3x3 average over in-bounds neighbors of in (row-major, width x height); host pointers.

__global__ void box_blur_kernel(int width, int height,
                                float *in, float *outt) {

    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    if (row < height && col < width) {

        int arr[] = {0, 1, -1};

        int count = 0;
        float sum = 0;

        for (int x : arr) {
            for (int y : arr) {

                int r = row + x;
                int c = col + y;

                if (r >= 0 && r < height &&
                    c >= 0 && c < width) {

                    sum += in[r * width + c];
                    count++;
                }
            }
        }

        float avg = sum / count;
        outt[row * width + col] = avg;
    }
}


void box_blur(const float* in, float* out, int width, int height) {
    // TODO: 2D kernel, neighbor loop with bounds checks, host memory management
    float *din , *dout;
    int n = height*width;
    cudaMalloc(&din,n*sizeof(float));
    cudaMalloc(&dout,n*sizeof(float));
    cudaMemcpy(din,in,n*sizeof(float),cudaMemcpyHostToDevice);
    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16,
                (height + 15) / 16);

    box_blur_kernel<<<blocks, threads>>>(
        width, height, din, dout
    );
    
    cudaMemcpy(out,dout,n*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(din);
    cudaFree(dout);



}

