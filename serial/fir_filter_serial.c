#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SIGNAL_SIZE 1000000
#define FILTER_SIZE 64

int main()
{
    double *input = (double *)malloc(SIGNAL_SIZE * sizeof(double));
    double *output = (double *)calloc(SIGNAL_SIZE, sizeof(double));
    double filter[FILTER_SIZE];

    srand(42);

    // Generate random signal
    for(int i=0;i<SIGNAL_SIZE;i++)
        input[i] = rand() % 100;

    // Simple averaging filter
    for(int i=0;i<FILTER_SIZE;i++)
        filter[i] = 1.0/FILTER_SIZE;

    clock_t start = clock();

    // FIR Filter
    for(int i=0;i<SIGNAL_SIZE;i++)
    {
        double sum = 0.0;

        for(int j=0;j<FILTER_SIZE;j++)
        {
            if(i-j>=0)
                sum += input[i-j] * filter[j];
        }

        output[i] = sum;
    }

    clock_t end = clock();

    double time_taken =
        (double)(end-start)/CLOCKS_PER_SEC;

    printf("Execution Time: %f seconds\n",
            time_taken);

    free(input);
    free(output);

    return 0;
}