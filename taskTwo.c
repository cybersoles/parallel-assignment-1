// John Roehsler 
// CS 4522
// Project 1 - Task Two

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>

#define ALIGNMENT 64
#define STRASSEN_THRESHOLD 128
#define CW_THRESHOLD 128
#define ABS_EPS 1e-8
#define REL_EPS 1e-8

// Timing
static double wall_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

// Memory allocation
static void* aligned_malloc(size_t bytes) {
    void* p = NULL;
    if (posix_memalign(&p, ALIGNMENT, bytes) != 0) return NULL;
    return p;
}

static double* alloc_mat(int n) {
    size_t bytes = (size_t)n * (size_t)n * sizeof(double);
    double* A = (double*)aligned_malloc(bytes);
    if (!A) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    return A;
}

static void zero_mat(double* A, int n) {
    memset(A, 0, (size_t)n * (size_t)n * sizeof(double));
}

static inline int next_power_of_2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

static inline size_t IDX(int i, int j, int ld) {
    return (size_t)i * (size_t)ld + (size_t)j;
}

static void init_random(double* A, int n) {
    for (int i = 0; i < n*n; i++) {
        A[i] = (double)rand() / (double)RAND_MAX;
    }
}

static int check_correctness(const double* Cref, const double* C, int n) {
    for (int i = 0; i < n*n; i++) {
        double a = Cref[i];
        double b = C[i];
        double diff = fabs(a - b);
        double tol = ABS_EPS + REL_EPS * fmax(fabs(a), fabs(b));
        if (diff > tol) return 0;
    }
    return 1;
}

// Block operations
static void add_block(const double* A, int lda, const double* B, int ldb,
                      double* C, int ldc, int n) {
    for (int i = 0; i < n; i++) {
        const double* ar = A + (size_t)i * lda;
        const double* br = B + (size_t)i * ldb;
        double* cr = C + (size_t)i * ldc;
        for (int j = 0; j < n; j++) cr[j] = ar[j] + br[j];
    }
}

static void sub_block(const double* A, int lda, const double* B, int ldb,
                      double* C, int ldc, int n) {
    for (int i = 0; i < n; i++) {
        const double* ar = A + (size_t)i * lda;
        const double* br = B + (size_t)i * ldb;
        double* cr = C + (size_t)i * ldc;
        for (int j = 0; j < n; j++) cr[j] = ar[j] - br[j];
    }
}

// GEMM
static void gemm_ikj(const double* A, const double* B, double* C, int n) {
    zero_mat(C, n);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double aik = A[IDX(i,k,n)];
            const double* bk = B + (size_t)k * n;
            double* ci = C + (size_t)i * n;
            for (int j = 0; j < n; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

static void gemm_block(const double* A, int lda, const double* B, int ldb,
                       double* C, int ldc, int n) {
    for (int i = 0; i < n; i++) {
        double* cr = C + (size_t)i * ldc;
        for (int j = 0; j < n; j++) cr[j] = 0.0;
    }

    for (int i = 0; i < n; i++) {
        double* cr = C + (size_t)i * ldc;
        for (int k = 0; k < n; k++) {
            double aik = A[IDX(i,k,lda)];
            const double* br = B + (size_t)k * ldb;
            for (int j = 0; j < n; j++) cr[j] += aik * br[j];
        }
    }
}

// Strassen Algorithm
static void strassen_rec(const double* A, int lda, const double* B, int ldb,
                         double* C, int ldc, int n) {
    if (n <= STRASSEN_THRESHOLD) {
        gemm_block(A, lda, B, ldb, C, ldc, n);
        return;
    }

    int m = n / 2;

    const double* A11 = A;
    const double* A12 = A + m;
    const double* A21 = A + (size_t)m * lda;
    const double* A22 = A + (size_t)m * lda + m;

    const double* B11 = B;
    const double* B12 = B + m;
    const double* B21 = B + (size_t)m * ldb;
    const double* B22 = B + (size_t)m * ldb + m;

    double* C11 = C;
    double* C12 = C + m;
    double* C21 = C + (size_t)m * ldc;
    double* C22 = C + (size_t)m * ldc + m;

    double* T1 = alloc_mat(m);
    double* T2 = alloc_mat(m);
    double* M1 = alloc_mat(m);
    double* M2 = alloc_mat(m);
    double* M3 = alloc_mat(m);
    double* M4 = alloc_mat(m);
    double* M5 = alloc_mat(m);
    double* M6 = alloc_mat(m);
    double* M7 = alloc_mat(m);

    add_block(A11, lda, A22, lda, T1, m, m);
    add_block(B11, ldb, B22, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M1, m, m);

    add_block(A21, lda, A22, lda, T1, m, m);
    strassen_rec(T1, m, B11, ldb, M2, m, m);

    sub_block(B12, ldb, B22, ldb, T2, m, m);
    strassen_rec(A11, lda, T2, m, M3, m, m);

    sub_block(B21, ldb, B11, ldb, T2, m, m);
    strassen_rec(A22, lda, T2, m, M4, m, m);

    add_block(A11, lda, A12, lda, T1, m, m);
    strassen_rec(T1, m, B22, ldb, M5, m, m);

    sub_block(A21, lda, A11, lda, T1, m, m);
    add_block(B11, ldb, B12, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M6, m, m);

    sub_block(A12, lda, A22, lda, T1, m, m);
    add_block(B21, ldb, B22, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M7, m, m);

    for (int i = 0; i < m; i++) {
        double* c = C11 + (size_t)i * ldc;
        double* m1 = M1 + (size_t)i * m;
        double* m4 = M4 + (size_t)i * m;
        double* m5 = M5 + (size_t)i * m;
        double* m7 = M7 + (size_t)i * m;
        for (int j = 0; j < m; j++) c[j] = m1[j] + m4[j] - m5[j] + m7[j];
    }

    for (int i = 0; i < m; i++) {
        double* c = C12 + (size_t)i * ldc;
        double* m3 = M3 + (size_t)i * m;
        double* m5 = M5 + (size_t)i * m;
        for (int j = 0; j < m; j++) c[j] = m3[j] + m5[j];
    }

    for (int i = 0; i < m; i++) {
        double* c = C21 + (size_t)i * ldc;
        double* m2 = M2 + (size_t)i * m;
        double* m4 = M4 + (size_t)i * m;
        for (int j = 0; j < m; j++) c[j] = m2[j] + m4[j];
    }

    for (int i = 0; i < m; i++) {
        double* c = C22 + (size_t)i * ldc;
        double* m1 = M1 + (size_t)i * m;
        double* m2 = M2 + (size_t)i * m;
        double* m3 = M3 + (size_t)i * m;
        double* m6 = M6 + (size_t)i * m;
        for (int j = 0; j < m; j++) c[j] = m1[j] - m2[j] + m3[j] + m6[j];
    }

    free(T1); free(T2);
    free(M1); free(M2); free(M3); free(M4); free(M5); free(M6); free(M7);
}

// CW
static void cw_rec(const double* A, int lda, const double* B, int ldb,
                   double* C, int ldc, int n) {
    if (n <= CW_THRESHOLD) {
        gemm_block(A, lda, B, ldb, C, ldc, n);
        return;
    }

    int m = n / 2;

    const double* A11 = A;
    const double* A12 = A + m;
    const double* A21 = A + (size_t)m * lda;
    const double* A22 = A + (size_t)m * lda + m;

    const double* B11 = B;
    const double* B12 = B + m;
    const double* B21 = B + (size_t)m * ldb;
    const double* B22 = B + (size_t)m * ldb + m;

    double* C11 = C;
    double* C12 = C + m;
    double* C21 = C + (size_t)m * ldc;
    double* C22 = C + (size_t)m * ldc + m;

    double* S1 = alloc_mat(m);
    double* S2 = alloc_mat(m);
    double* S3 = alloc_mat(m);
    double* S4 = alloc_mat(m);

    double* T1 = alloc_mat(m);
    double* T2 = alloc_mat(m);
    double* T3 = alloc_mat(m);
    double* T4 = alloc_mat(m);

    double* M1 = alloc_mat(m);
    double* M2 = alloc_mat(m);
    double* M3 = alloc_mat(m);
    double* M4 = alloc_mat(m);
    double* M5 = alloc_mat(m);
    double* M6 = alloc_mat(m);
    double* M7 = alloc_mat(m);

    double* U2 = alloc_mat(m);
    double* U3 = alloc_mat(m);
    double* U4 = alloc_mat(m);

    add_block(A21, lda, A22, lda, S1, m, m);
    sub_block(S1, m, A11, lda, S2, m, m);
    sub_block(A11, lda, A21, lda, S3, m, m);
    sub_block(A12, lda, S2, m, S4, m, m);

    sub_block(B12, ldb, B11, ldb, T1, m, m);
    sub_block(B22, ldb, T1, m, T2, m, m);
    sub_block(B22, ldb, B12, ldb, T3, m, m);
    sub_block(T2, m, B21, ldb, T4, m, m);

    cw_rec(A11, lda, B11, ldb, M1, m, m);
    cw_rec(A12, lda, B21, ldb, M2, m, m);
    cw_rec(S4, m, B22, ldb, M3, m, m);
    cw_rec(A22, lda, T4, m, M4, m, m);
    cw_rec(S1, m, T1, m, M5, m, m);
    cw_rec(S2, m, T2, m, M6, m, m);
    cw_rec(S3, m, T3, m, M7, m, m);

    add_block(M1, m, M6, m, U2, m, m);
    add_block(U2, m, M7, m, U3, m, m);
    add_block(U2, m, M5, m, U4, m, m);

    add_block(M1, m, M2, m, C11, ldc, m);
    add_block(U4, m, M3, m, C12, ldc, m);
    sub_block(U3, m, M4, m, C21, ldc, m);
    add_block(U3, m, M5, m, C22, ldc, m);

    free(S1); free(S2); free(S3); free(S4);
    free(T1); free(T2); free(T3); free(T4);
    free(M1); free(M2); free(M3); free(M4); free(M5); free(M6); free(M7);
    free(U2); free(U3); free(U4);
}

// Padding wrappers
static void run_strassen(const double* A, const double* B, double* C, int n) {
    int p = next_power_of_2(n);
    if (p == n) {
        strassen_rec(A, n, B, n, C, n, n);
        return;
    }
    double* Ap = alloc_mat(p);
    double* Bp = alloc_mat(p);
    double* Cp = alloc_mat(p);
    zero_mat(Ap, p);
    zero_mat(Bp, p);

    for (int i = 0; i < n; i++) {
        memcpy(Ap + (size_t)i * p, A + (size_t)i * n, (size_t)n * sizeof(double));
        memcpy(Bp + (size_t)i * p, B + (size_t)i * n, (size_t)n * sizeof(double));
    }

    strassen_rec(Ap, p, Bp, p, Cp, p, p);

    for (int i = 0; i < n; i++) {
        memcpy(C + (size_t)i * n, Cp + (size_t)i * p, (size_t)n * sizeof(double));
    }

    free(Ap); free(Bp); free(Cp);
}

static void run_cw(const double* A, const double* B, double* C, int n) {
    int p = next_power_of_2(n);
    if (p == n) {
        cw_rec(A, n, B, n, C, n, n);
        return;
    }
    double* Ap = alloc_mat(p);
    double* Bp = alloc_mat(p);
    double* Cp = alloc_mat(p);
    zero_mat(Ap, p);
    zero_mat(Bp, p);

    for (int i = 0; i < n; i++) {
        memcpy(Ap + (size_t)i * p, A + (size_t)i * n, (size_t)n * sizeof(double));
        memcpy(Bp + (size_t)i * p, B + (size_t)i * n, (size_t)n * sizeof(double));
    }

    cw_rec(Ap, p, Bp, p, Cp, p, p);

    for (int i = 0; i < n; i++) {
        memcpy(C + (size_t)i * n, Cp + (size_t)i * p, (size_t)n * sizeof(double));
    }

    free(Ap); free(Bp); free(Cp);
}

int main(int argc, char** argv) {
    int sizes_default[] = {1024, 2048, 4096, 8192};
    int sizes[4];
    int num = 4;

    for (int i = 0; i < 4; i++) sizes[i] = sizes_default[i];

    if (argc == 2) {
        int n = atoi(argv[1]);
        if (n >= 64 && n <= 8192) {
            sizes[0] = n;
            num = 1;
        }
    }

    srand((unsigned)time(NULL));

    double gemm_times[4] = {0};
    double strassen_times[4] = {0};
    double cw_times[4] = {0};

    for (int t = 0; t < num; t++) {
        int n = sizes[t];
        
        printf("n = %d\n", n);

        double* A = alloc_mat(n);
        double* B = alloc_mat(n);
        double* Cg = alloc_mat(n);
        double* Cs = alloc_mat(n);
        double* Cw = alloc_mat(n);

        init_random(A, n);
        init_random(B, n);

        double start;

        start = wall_time();
        gemm_ikj(A, B, Cg, n);
        gemm_times[t] = wall_time() - start;

        start = wall_time();
        run_strassen(A, B, Cs, n);
        strassen_times[t] = wall_time() - start;

        start = wall_time();
        run_cw(A, B, Cw, n);
        cw_times[t] = wall_time() - start;

        int okS = check_correctness(Cg, Cs, n);
        int okW = check_correctness(Cg, Cw, n);

        printf("strassen: %s\n", okS ? "pass" : "fail");
        printf("cw: %s\n", okW ? "pass" : "fail");

        free(A); free(B); free(Cg); free(Cs); free(Cw);
    }

    printf("\n%-10s %-15s %-15s %-15s\n", "n", "gemm", "strassen", "c-w");
    
    for (int t = 0; t < num; t++) {
        printf("%-10d %-15.4f %-15.4f %-15.4f\n", 
               sizes[t], 
               gemm_times[t], 
               strassen_times[t], 
               cw_times[t]);
    }

    return 0;
}