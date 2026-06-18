#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define SIGNAL_SIZE 10000000
#define FILTER_SIZE 64

int main() {
    double *input = (double *)malloc(SIGNAL_SIZE * sizeof(double));
    double *output = (double *)calloc(SIGNAL_SIZE, sizeof(double));
    double *filter = (double *)malloc(FILTER_SIZE * sizeof(double));

    // Initialize data inputs
    for (int i = 0; i < SIGNAL_SIZE; i++) {
        input[i] = (double)(i % 100);
    }
    
    // Dynamic initialization of the moving averaging filter coefficients
    for (int j = 0; j < FILTER_SIZE; j++) {
        filter[j] = 1.0 / FILTER_SIZE;
    }

    double start_time = omp_get_wtime();

    // Parallelize the outer loop with explicit scope boundary assertions
    #pragma omp parallel for schedule(static) 
    for (int i = 0; i < SIGNAL_SIZE; i++) {
        double sum = 0.0;
        
        for (int j = 0; j < FILTER_SIZE; j++) {
            if (i - j >= 0) {
                sum += input[i - j] * filter[j];
            }
        }
        output[i] = sum;
    }

    double end_time = omp_get_wtime();

    printf("OpenMP Execution Time: %f seconds with %d threads\n", 
           (end_time - start_time), omp_get_max_threads());
    printf("Sample Output [100]: %f\n", output[100]);

    // Deallocate data tiers safely from the heap
    free(input);
    free(output);
    free(filter);
    
    return 0;
}