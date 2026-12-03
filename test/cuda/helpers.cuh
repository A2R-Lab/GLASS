#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>

// Read n float32 values from a binary file into newly allocated host memory.
// Caller is responsible for free().
inline float* read_host_vec(const char* path, int n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float* h = (float*)malloc(n * sizeof(float));
    if (!h) { fprintf(stderr, "malloc failed\n"); exit(1); }
    if (fread(h, sizeof(float), n, f) != (size_t)n) {
        fprintf(stderr, "Short read from %s\n", path); exit(1);
    }
    fclose(f);
    return h;
}

// Read n float32 values from a binary file directly into device memory.
inline float* read_device_vec(const char* path, int n) {
    float* h = read_host_vec(path, n);
    float* d;
    cudaMalloc(&d, n * sizeof(float));
    cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice);
    free(h);
    return d;
}

// Print n device float32 values to stdout as space-separated values followed by
// newline. Printed from the HOST after a copy: device printf drains through a
// FIFO whose default size is platform-dependent (1 MB on a Jetson AGX Orin,
// 8 MB on an RTX 5090) and a long dump is silently truncated when it fills
// (seen 2026-10-31: 2048 values, then nothing). Same format as before.
inline void print_device_vec(float* d, int n) {
    float* h = (float*)malloc(n * sizeof(float));
    cudaDeviceSynchronize();
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) {
        printf("%.8g", h[i]);
        if (i < n - 1) printf(" ");
    }
    printf("\n");
    free(h);
}

// Print n host float32 values to stdout.
inline void print_host_vec(float* h, int n) {
    for (int i = 0; i < n; i++) {
        printf("%.8g", h[i]);
        if (i < n - 1) printf(" ");
    }
    printf("\n");
}

// Convenience: alloc n floats on device, zero-initialized.
inline float* alloc_device_vec(int n) {
    float* d;
    cudaMalloc(&d, n * sizeof(float));
    cudaMemset(d, 0, n * sizeof(float));
    return d;
}

// Copy device vector to newly allocated host memory.
inline float* device_to_host(float* d, int n) {
    float* h = (float*)malloc(n * sizeof(float));
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

// ─── precision-generic helpers (f32 / f64 drivers) ───────────────────────────
// A driver that validates both precisions templates its body on T and starts
// main() with glass_test_pop_f64(argc, argv): a leading `--f64` argument selects
// T = double and is removed, so the positional arguments are unchanged. Operand
// files stay float32 (the harness convention) and are widened to T exactly, so
// the float64 oracle sees the same values the device does.
//
// `--f64x` also selects T = double, and the operands read through the *_as
// readers below are then float64 files. Float32 operands cannot show a routine
// that narrows a value it only moves or compares (copy, swap, iamax): the
// narrowed value equals the operand. Native double operands that differ below
// float resolution can.

// Whether the *_as readers expect float64 operand files (set by --f64x).
inline bool& glass_test_f64_operands() { static bool flag = false; return flag; }

// Remove a leading "--f64" or "--f64x" from argv; return whether one was present.
inline bool glass_test_pop_f64(int& argc, char** argv) {
    if (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 'f' &&
        argv[1][3] == '6' && argv[1][4] == '4' &&
        (argv[1][5] == 0 || (argv[1][5] == 'x' && argv[1][6] == 0))) {
        glass_test_f64_operands() = (argv[1][5] == 'x');
        for (int i = 1; i + 1 < argc; i++) argv[i] = argv[i + 1];
        argc--;
        return true;
    }
    return false;
}

// Read n operand values from a file into host memory as T: float32 values
// widened exactly, or float64 values under --f64x.
template <typename T>
inline T* read_host_vec_as(const char* path, int n) {
    T* h = (T*)malloc((n > 0 ? n : 1) * sizeof(T));
    if (!h) { fprintf(stderr, "malloc failed\n"); exit(1); }
    if (glass_test_f64_operands()) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
        double* d = (double*)malloc((n > 0 ? n : 1) * sizeof(double));
        if (!d) { fprintf(stderr, "malloc failed\n"); exit(1); }
        if (fread(d, sizeof(double), n, f) != (size_t)n) {
            fprintf(stderr, "Short read from %s\n", path); exit(1);
        }
        fclose(f);
        for (int i = 0; i < n; i++) h[i] = (T)d[i];
        free(d);
        return h;
    }
    float* f = read_host_vec(path, n);
    for (int i = 0; i < n; i++) h[i] = (T)f[i];
    free(f);
    return h;
}

// Read n operand values from a file into device memory as T (see above).
template <typename T>
inline T* read_device_vec_as(const char* path, int n) {
    T* h = read_host_vec_as<T>(path, n);
    T* d;
    cudaMalloc(&d, (n > 0 ? n : 1) * sizeof(T));
    cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice);
    free(h);
    return d;
}

// Print n host values of type T: float keeps the historical %.8g, double
// prints %.17g so the float64 round trip is exact.
template <typename T>
inline void print_host_vec_as(const T* h, int n) {
    for (int i = 0; i < n; i++) {
        if (sizeof(T) == 8) printf("%.17g", (double)h[i]);
        else                printf("%.8g", (double)h[i]);
        if (i < n - 1) printf(" ");
    }
    printf("\n");
}

// Print n device values of type T (host-side, see print_device_vec).
template <typename T>
inline void print_device_vec_as(const T* d, int n) {
    T* h = (T*)malloc((n > 0 ? n : 1) * sizeof(T));
    cudaDeviceSynchronize();
    cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost);
    print_host_vec_as<T>(h, n);
    free(h);
}

// Alloc n zero-initialized values of type T on the device.
template <typename T>
inline T* alloc_device_vec_as(int n) {
    T* d;
    cudaMalloc(&d, (n > 0 ? n : 1) * sizeof(T));
    cudaMemset(d, 0, (n > 0 ? n : 1) * sizeof(T));
    return d;
}

// Copy n device values of type T to newly allocated host memory.
template <typename T>
inline T* device_to_host_as(const T* d, int n) {
    T* h = (T*)malloc((n > 0 ? n : 1) * sizeof(T));
    cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
