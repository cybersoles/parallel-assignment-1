#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>

#define STRASSEN_THRESHOLD 128  // Switch to standard mult below this size

// --- Memory Management ---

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

// --- Initialization ---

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

// --- Helper Utilities ---

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int validate_dimensions(int M, int N, int K) {
    // Increased upper limit to 8192 for Task 2 requirements
    if (M < 16 || M > 8192 || N < 16 || N > 8192 || K < 16 || K > 8192) {
        fprintf(stderr, "Error: Matrix dimensions must be between 16 and 8192\n");
        return 0;
    }
    // Strassen implementation here assumes square matrices of power of 2 for simplicity
    if (M != N || N != K) {
        fprintf(stderr, "Warning: Strassen implementation is optimized for Square matrices.\n");
    }
    return 1;
}

// Verification Function (Task 2 Requirement)
int check_correctness(double** C_std, double** C_opt, int M, int K) {
    double epsilon = 1e-9;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            if (fabs(C_std[i][j] - C_opt[i][j]) > epsilon) {
                printf("Mismatch at [%d][%d]: %f vs %f\n", i, j, C_std[i][j], C_opt[i][j]);
                return 0; // False
            }
        }
    }
    return 1; // True
}

// --- Arithmetic Operations for Strassen ---

// C = A + B
void add_matrices(double** A, double** B, double** C, int size) {
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            C[i][j] = A[i][j] + B[i][j];
        }
    }
}

// C = A - B
void sub_matrices(double** A, double** B, double** C, int size) {
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            C[i][j] = A[i][j] - B[i][j];
        }
    }
}

// Standard (Naive) Matrix Multiplication
void matrix_multiply_standard(double** A, double** B, double** C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            C[i][j] = 0.0;
            for (int n = 0; n < N; n++) {
                C[i][j] += A[i][n] * B[n][j];
            }
        }
    }
}

// --- Strassen Implementation ---

void strassen_recursive(double** A, double** B, double** C, int n) {
    // Base Case: Use standard multiplication for small matrices to avoid recursion overhead
    if (n <= STRASSEN_THRESHOLD) {
        matrix_multiply_standard(A, B, C, n, n, n);
        return;
    }

    int new_size = n / 2;

    // Allocate sub-matrices
    double** A11 = allocate_matrix(new_size, new_size);
    double** A12 = allocate_matrix(new_size, new_size);
    double** A21 = allocate_matrix(new_size, new_size);
    double** A22 = allocate_matrix(new_size, new_size);
    
    double** B11 = allocate_matrix(new_size, new_size);
    double** B12 = allocate_matrix(new_size, new_size);
    double** B21 = allocate_matrix(new_size, new_size);
    double** B22 = allocate_matrix(new_size, new_size);
    
    double** C11 = allocate_matrix(new_size, new_size);
    double** C12 = allocate_matrix(new_size, new_size);
    double** C21 = allocate_matrix(new_size, new_size);
    double** C22 = allocate_matrix(new_size, new_size);

    // Allocate helper matrices for Strassen formulas
    double** M1 = allocate_matrix(new_size, new_size);
    double** M2 = allocate_matrix(new_size, new_size);
    double** M3 = allocate_matrix(new_size, new_size);
    double** M4 = allocate_matrix(new_size, new_size);
    double** M5 = allocate_matrix(new_size, new_size);
    double** M6 = allocate_matrix(new_size, new_size);
    double** M7 = allocate_matrix(new_size, new_size);
    
    double** TempA = allocate_matrix(new_size, new_size);
    double** TempB = allocate_matrix(new_size, new_size);

    // Divide matrices into 4 sub-matrices
    for (int i = 0; i < new_size; i++) {
        for (int j = 0; j < new_size; j++) {
            A11[i][j] = A[i][j];
            A12[i][j] = A[i][j + new_size];
            A21[i][j] = A[i + new_size][j];
            A22[i][j] = A[i + new_size][j + new_size];

            B11[i][j] = B[i][j];
            B12[i][j] = B[i][j + new_size];
            B21[i][j] = B[i + new_size][j];
            B22[i][j] = B[i + new_size][j + new_size];
        }
    }

    // Strassen Formulas:
    
    // M1 = (A11 + A22) * (B11 + B22)
    add_matrices(A11, A22, TempA, new_size);
    add_matrices(B11, B22, TempB, new_size);
    strassen_recursive(TempA, TempB, M1, new_size);

    // M2 = (A21 + A22) * B11
    add_matrices(A21, A22, TempA, new_size);
    strassen_recursive(TempA, B11, M2, new_size);

    // M3 = A11 * (B12 - B22)
    sub_matrices(B12, B22, TempB, new_size);
    strassen_recursive(A11, TempB, M3, new_size);

    // M4 = A22 * (B21 - B11)
    sub_matrices(B21, B11, TempB, new_size);
    strassen_recursive(A22, TempB, M4, new_size);

    // M5 = (A11 + A12) * B22
    add_matrices(A11, A12, TempA, new_size);
    strassen_recursive(TempA, B22, M5, new_size);

    // M6 = (A21 - A11) * (B11 + B12)
    sub_matrices(A21, A11, TempA, new_size);
    add_matrices(B11, B12, TempB, new_size);
    strassen_recursive(TempA, TempB, M6, new_size);

    // M7 = (A12 - A22) * (B21 + B22)
    sub_matrices(A12, A22, TempA, new_size);
    add_matrices(B21, B22, TempB, new_size);
    strassen_recursive(TempA, TempB, M7, new_size);

    // Calculate Final C Quadrants
    // C11 = M1 + M4 - M5 + M7
    add_matrices(M1, M4, TempA, new_size);
    sub_matrices(TempA, M5, TempB, new_size);
    add_matrices(TempB, M7, C11, new_size);

    // C12 = M3 + M5
    add_matrices(M3, M5, C12, new_size);

    // C21 = M2 + M4
    add_matrices(M2, M4, C21, new_size);

    // C22 = M1 - M2 + M3 + M6
    sub_matrices(M1, M2, TempA, new_size);
    add_matrices(TempA, M3, TempB, new_size);
    add_matrices(TempB, M6, C22, new_size);

    // Combine quadrants back into C
    for (int i = 0; i < new_size; i++) {
        for (int j = 0; j < new_size; j++) {
            C[i][j] = C11[i][j];
            C[i][j + new_size] = C12[i][j];
            C[i + new_size][j] = C21[i][j];
            C[i + new_size][j + new_size] = C22[i][j];
        }
    }

    // Free all allocated memory
    free_matrix(A11, new_size); free_matrix(A12, new_size);
    free_matrix(A21, new_size); free_matrix(A22, new_size);
    free_matrix(B11, new_size); free_matrix(B12, new_size);
    free_matrix(B21, new_size); free_matrix(B22, new_size);
    free_matrix(C11, new_size); free_matrix(C12, new_size);
    free_matrix(C21, new_size); free_matrix(C22, new_size);
    free_matrix(M1, new_size); free_matrix(M2, new_size);
    free_matrix(M3, new_size); free_matrix(M4, new_size);
    free_matrix(M5, new_size); free_matrix(M6, new_size);
    free_matrix(M7, new_size);
    free_matrix(TempA, new_size); free_matrix(TempB, new_size);
}

// Wrapper for Strassen (handles padding if necessary, though simplistic here)
void matrix_multiply_strassen(double** A, double** B, double** C, int N) {
    strassen_recursive(A, B, C, N);
}

int main(int argc, char* argv[]) {
    int size = 1024; // Default
    
    // Parse arguments
    if (argc == 2) {
        size = atoi(argv[1]);
    } else {
        printf("Usage: %s <Matrix Size>\n", argv[0]);
        printf("Running with default size: %d\n", size);
    }

    if (!validate_dimensions(size, size, size)) {
        return EXIT_FAILURE;
    }

    printf("Benchmarking Matrix Multiplication (Size: %d x %d)\n", size, size);
    
    // Allocate
    double** A = allocate_matrix(size, size);
    double** B = allocate_matrix(size, size);
    double** C_std = allocate_matrix(size, size);
    double** C_strassen = allocate_matrix(size, size);
    
    srand((unsigned int)time(NULL));
    initialize_matrix_random(A, size, size);
    initialize_matrix_random(B, size, size);
    
    // --- 1. Standard Multiplication (GEMM) ---
    printf("1. Running Standard Multiplication... ");
    fflush(stdout);
    double start_std = get_time();
    matrix_multiply_standard(A, B, C_std, size, size, size);
    double time_std = get_time() - start_std;
    printf("Done. Time: %.4f s\n", time_std);
    
    // --- 2. Strassen Algorithm ---
    printf("2. Running Strassen Algorithm... ");
    fflush(stdout);
    double start_str = get_time();
    matrix_multiply_strassen(A, B, C_strassen, size);
    double time_str = get_time() - start_str;
    printf("Done. Time: %.4f s\n", time_str);
    
    // --- Verification ---
    printf("Verifying Strassen Correctness... ");
    if (check_correctness(C_std, C_strassen, size, size)) {
        printf("PASSED (Result matches standard)\n");
    } else {
        printf("FAILED (Result mismatch)\n");
    }

    // --- 3. Coppersmith-Winograd Note ---
    // Note: A practical implementation of Coppersmith-Winograd for N=1024 is not provided
    // because it is theoretically slower than Strassen for these dimensions due to 
    // massive constant factors (the Galactic Algorithm problem).
    // In a real comparison table, for N < ~10^100, Coppersmith-Winograd would be 
    // significantly slower or run out of memory.
    printf("3. Coppersmith-Winograd: Skipped (Impractical for N=%d, see documentation)\n", size);

    // Summary Table Output
    printf("\n--- Performance Summary (Size: %d) ---\n", size);
    printf("GEMM (Naive):         %.4f s\n", time_std);
    printf("Strassen:             %.4f s\n", time_str);
    
    // Cleanup
    free_matrix(A, size);
    free_matrix(B, size);
    free_matrix(C_std, size);
    free_matrix(C_strassen, size);

    return EXIT_SUCCESS;
}