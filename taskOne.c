// John Roehsler 
// CS 4522
// Project 1 - Task One

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>

// Allocate memory 
double** allocate_matrix(int rows, int cols) {
    double** matrix = (double**)malloc(rows * sizeof(double*));
    if (matrix == NULL) {
        fprintf(stderr, "Error: Memory allocation failed for matrix rows\n");
        exit(EXIT_FAILURE);
    }
    
    for (int i = 0; i < rows; i++) {
        matrix[i] = (double*)malloc(cols * sizeof(double));
        if (matrix[i] == NULL) {
            fprintf(stderr, "Error: Memory allocation failed for row %d\n", i);
            exit(EXIT_FAILURE);
        }
    }
    return matrix;
}

void free_matrix(double** matrix, int rows) {
    for (int i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

// Make a matrix with random values 
void initialize_matrix_random(double** matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (double)rand() / RAND_MAX;
        }
    }
}

// Create a matrix with zeros
void initialize_matrix_zero(double** matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = 0.0;
        }
    }
}

// Basic matrix multiplication
void matrix_multiply(double** A, double** B, double** C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            C[i][j] = 0.0;
            for (int n = 0; n < N; n++) {
                C[i][j] += A[i][n] * B[n][j];
            }
        }
    }
}

// Function to get current time
double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main(int argc, char* argv[]) {
    int M, N, K;
    
    // Parse command line arguments or use default values
    if (argc == 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    } else if (argc == 1) {
        // Default values for testing
        printf("Usage: %s <M> <N> <K>\n", argv[0]);
        printf("Using default values: M=1024, N=1024, K=1024\n\n");
        M = 1024;
        N = 1024;
        K = 1024;
    } else {
        printf("Usage: %s <M> <N> <K>\n", argv[0]);
        printf("  M, N, K: Matrix dimensions (512 ~ 2048)\n");
        printf("  A is M x N, B is N x K, C = A * B is M x K\n");
        return EXIT_FAILURE;
    }


    printf("Matrix dimensions:\n");
    printf("  A: %d x %d\n", M, N);
    printf("  B: %d x %d\n", N, K);
    printf("  C: %d x %d\n", M, K);
    
    // Seed random number generator
    srand((unsigned int)time(NULL));
    
    // Allocate matrices
    double start_alloc = get_time();
    
    double** A = allocate_matrix(M, N);
    double** B = allocate_matrix(N, K);
    double** C = allocate_matrix(M, K);
    
    double end_alloc = get_time();
    printf("Allocation time: %.6f seconds\n", end_alloc - start_alloc);
    
    // Initialize matrices with random values
    printf("Initializing matrices with random values!\n");
    double start_init = get_time();
    
    initialize_matrix_random(A, M, N);
    initialize_matrix_random(B, N, K);
    initialize_matrix_zero(C, M, K);
    
    double end_init = get_time();
    printf("Initialization time: %.6f seconds\n", end_init - start_init);
    
    // Perform matrix multiplication
    printf("Performing matrix multiplication!\n");
    double start_mult = get_time();
    
    matrix_multiply(A, B, C, M, N, K);
    
    double end_mult = get_time();
    double mult_time = end_mult - start_mult;
    
    printf("Allocation time: %.6f seconds\n", end_alloc - start_alloc);
    printf("Initialization time: %.6f seconds\n", end_init - start_init);
    printf("Matrix multiplication time: %f seconds\n", mult_time);
    
    
    // Free the allocated memory
    free_matrix(A, M);
    free_matrix(B, N);
    free_matrix(C, M);
 
    return EXIT_SUCCESS;
}