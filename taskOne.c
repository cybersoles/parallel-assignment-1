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
            fprintf(stderr, "Error: Memory allocation failed for matrix column %d\n", i);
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

// Function to initialize a matrix with random values [cite: 29]
void initialize_matrix_random(double** matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (double)rand() / RAND_MAX;
        }
    }
}

void initialize_matrix_zero(double** matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = 0.0;
        }
    }
}

// Basic matrix multiplication: C = A * B [cite: 21, 22, 26]
void matrix_multiply(double** A, double** B, double** C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            C[i][j] = 0.0;
            for (int n_idx = 0; n_idx < N; n_idx++) { // Changed n to n_idx to avoid confusion with dimension N
                C[i][j] += A[i][n_idx] * B[n_idx][j]; [cite: 23]
            }
        }
    }
}

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int validate_dimensions(int M, int N, int K) {
    // Dimension check: 512 ~ 2048 
    if (M < 512 || M > 2048 || N < 512 || N > 2048 || K < 512 || K > 2048) {
        fprintf(stderr, "Error: Matrix dimensions must be between 512 and 2048\n"); // Fixed printf to fprintf
        return 0;
    }
    return 1;
}

void print_matrix_sample(double** matrix, int rows, int cols, const char* name) {
    printf("\n%s (showing top-left 4x4 corner):\n", name);
    int display_rows = (rows < 4) ? rows : 4;
    int display_cols = (cols < 4) ? cols : 4;
    
    for (int i = 0; i < display_rows; i++) {
        for (int j = 0; j < display_cols; j++) {
            printf("%8.4f ", matrix[i][j]);
        }
        printf("\n");
    }
}

int main(int argc, char* argv[]) {
    int M, N, K;
    
    if (argc == 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    } else {
        printf("Using default values: M=1024, N=1024, K=1024\n\n");
        M = 1024; N = 1024; K = 1024;
    }
    
    if (!validate_dimensions(M, N, K)) return EXIT_FAILURE;

    srand((unsigned int)time(NULL));
    
    double** A = allocate_matrix(M, N);
    double** B = allocate_matrix(N, K);
    double** C = allocate_matrix(M, K);
    
    initialize_matrix_random(A, M, N); [cite: 29]
    initialize_matrix_random(B, N, K); [cite: 29]
    
    printf("Performing matrix multiplication...\n");
    double start_mult = get_time();
    matrix_multiply(A, B, C, M, N, K);
    double end_mult = get_time();
    
    // The time taken for the matrix calculation 
    printf("Matrix multiplication time: %f seconds\n", end_mult - start_mult);
    
    print_matrix_sample(C, M, K, "Matrix C Result");

    free_matrix(A, M);
    free_matrix(B, N);
    free_matrix(C, M);
 
    return EXIT_SUCCESS;
}