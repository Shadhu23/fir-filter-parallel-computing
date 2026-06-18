#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define SIGNAL_SIZE 10000000
#define FILTER_SIZE 64 

__constant__ double d_filter[FILTER_SIZE];

__global__ void fir_kernel(double *input, double *output, int signal_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < signal_size)
    {
        double sum = 0.0;
        for (int j = 0; j < FILTER_SIZE; j++)
        {
            if (i - j >= 0)
            {
                sum += input[i - j] * d_filter[j];
            }
        }
        output[i] = sum;
    }
}

int main()
{
    size_t bytes = SIGNAL_SIZE * sizeof(double);

    double *h_input = (double *)malloc(bytes);
    double *h_output = (double *)malloc(bytes);
    double h_filter[FILTER_SIZE];

    // Normalized runtime filter initialization
    for (int i = 0; i < FILTER_SIZE; i++)
    {
        h_filter[i] = 1.0 / FILTER_SIZE;
    }

    for (int i = 0; i < SIGNAL_SIZE; i++)
    {
        h_input[i] = (double)(i % 100);
    }

    double *d_input;
    double *d_output;

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_filter, h_filter, FILTER_SIZE * sizeof(double));

    int threadsPerBlock = 256;
    int blocksPerGrid = (SIGNAL_SIZE + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    fir_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, SIGNAL_SIZE);

    cudaDeviceSynchronize();

    // Runtime Error Boundary Assertion
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA Pipeline Error Matrix: %s\n", cudaGetErrorString(err));
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("CUDA Execution Time: %f seconds\n", milliseconds / 1000.0);
    printf("Sample Output [100]: %f\n", h_output[100]);

    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);

    return 0;
}