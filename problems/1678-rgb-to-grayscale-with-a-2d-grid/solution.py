#include <cuda_runtime.h>

// gray[r*width + c] = (77 R + 150 G + 29 B + 128) >> 8 for interleaved RGB; host pointers.
__global__ void dimension_kernel(int  width , int height ,const unsigned char *rgb , unsigned char *grayout){
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    if(row < height && col < width ){
        int rgbindex= 3*(row*width+ col);
        int R = rgb[rgbindex];
        int G=rgb[rgbindex+1];
        int B= rgb[rgbindex+2] ;
        grayout[row*width+ col] = (77*R + 150*G + 29*B + 128) >> 8;
    }

}
void rgb_to_gray(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    // TODO: 2D kernel (x = column, y = row) and host memory management
    unsigned char *din;
    unsigned char *dout;
    cudaMalloc(&din,3*width*height*sizeof( unsigned char));
    cudaMalloc(&dout,width*height*sizeof(unsigned char));
    cudaMemcpy(din,rgb,3*width*height*sizeof(unsigned char),cudaMemcpyHostToDevice);
    dim3 gridsize(
    (width + 15)/16,
    (height + 15)/16);
    dim3 blocksize(16,16);
    dimension_kernel<<<gridsize,blocksize>>>(width,height,din,dout);
    cudaMemcpy(gray,dout,width*height*sizeof(unsigned char),cudaMemcpyDeviceToHost);
    cudaFree(din);
    cudaFree(dout);
}
