#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define SIGNAL_SIZE 10000000
#define FILTER_SIZE 64

int main(int argc, char** argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double *global_input = NULL;
    double *global_output = NULL;
    double filter[FILTER_SIZE];

    if (rank == 0) {
        global_input = (double *)malloc(SIGNAL_SIZE * sizeof(double));
        global_output = (double *)calloc(SIGNAL_SIZE, sizeof(double));
        for (int i = 0; i < SIGNAL_SIZE; i++) global_input[i] = (double)(i % 100);
    }
    
    for (int j = 0; j < FILTER_SIZE; j++) filter[j] = 0.015625;

    int local_size = SIGNAL_SIZE / size;
    double *local_output = (double *)calloc(local_size, sizeof(double));
    
    // Allocate space for local chunk and historical halo cells
    double *local_input = (double *)malloc((local_size + FILTER_SIZE) * sizeof(double));

    double start_time = MPI_Wtime();

    // Scatter primary block data chunks
    MPI_Scatter(global_input, local_size, MPI_DOUBLE, 
                &local_input[FILTER_SIZE], local_size, MPI_DOUBLE, 
                0, MPI_COMM_WORLD);

    // Halo Data Exchange via P2P Communication
    if (rank > 0) {
        MPI_Recv(local_input, FILTER_SIZE, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    if (rank < size - 1) {
        MPI_Send(&local_input[FILTER_SIZE + local_size - FILTER_SIZE], FILTER_SIZE, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD);
    }

    // Run localized convolution computations
    for (int i = 0; i < local_size; i++) {
        double sum = 0.0;
        int global_i = rank * local_size + i;
        
        for (int j = 0; j < FILTER_SIZE; j++) {
            if (global_i - j >= 0) {
                sum += local_input[FILTER_SIZE + i - j] * filter[j];
            }
        }
        local_output[i] = sum;
    }

    // Gather distributed execution metrics back to Master
    MPI_Gather(local_output, local_size, MPI_DOUBLE, global_output, local_size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    if (rank == 0) {
        printf("MPI Execution Time: %f seconds with %d processes\n", (end_time - start_time), size);
        printf("Verification Sample - Output[1000]: %.4f\n", global_output[1000]);
        free(global_input);
        free(global_output);
    }

    free(local_input);
    free(local_output);
    MPI_Finalize();
    return 0;
}