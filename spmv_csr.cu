/**
 * Theme 9: Sparse Matrix-Vector Multiplication (CSR) on GPU
 *
 * Implements:
 *   1. CPU CSR SpMV reference (verification baseline)
 *   2. GPU Scalar CSR kernel (1 thread per row)
 *   3. GPU Vector CSR kernel (1 warp = 32 threads per row with __shfl_down_sync)
 *   4. cuSPARSE reference (cusparseSpMV, optional via -DNO_CUSPARSE)
 *
 * Benchmarks across matrices of varying sparsity, uniform row lengths,
 * and power-law skewed row lengths to study irregular memory access and
 * warp load imbalance. Exports metrics to results.csv.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifndef NO_CUSPARSE
#include <cusparse.h>
#endif

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#ifndef NO_CUSPARSE
#define CUSPARSE_CHECK(call)                                                   \
    do {                                                                       \
        cusparseStatus_t status__ = (call);                                    \
        if (status__ != CUSPARSE_STATUS_SUCCESS) {                             \
            std::fprintf(stderr, "cuSPARSE error at %s:%d: %s\n", __FILE__,    \
                         __LINE__, cusparseGetErrorString(status__));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)
#endif

struct CSRMatrix {
    std::string name;
    int rows = 0;
    int cols = 0;
    int nnz = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<float> values;
};

struct BenchmarkResult {
    std::string matrix_name;
    int rows;
    int cols;
    int nnz;
    double avg_row_len;
    double sparsity_pct;
    std::string kernel;
    double time_ms;
    double gflops;
    double gbps;
    float max_err;
    bool passed;
};

// ---------------------------------------------------------------------------
// 1. CPU Reference CSR SpMV
// ---------------------------------------------------------------------------
void spmv_csr_cpu(const CSRMatrix& mat, const std::vector<float>& x,
                  std::vector<float>& y) {
    for (int row = 0; row < mat.rows; ++row) {
        double sum = 0.0;
        for (int idx = mat.row_ptr[row]; idx < mat.row_ptr[row + 1]; ++idx) {
            sum += static_cast<double>(mat.values[idx]) *
                   static_cast<double>(x[mat.col_idx[idx]]);
        }
        y[row] = static_cast<float>(sum);
    }
}

// ---------------------------------------------------------------------------
// 2. GPU Scalar CSR Kernel: One thread per row
// ---------------------------------------------------------------------------
__global__ void spmv_csr_scalar_kernel(int num_rows,
                                       const int* __restrict__ row_ptr,
                                       const int* __restrict__ col_idx,
                                       const float* __restrict__ values,
                                       const float* __restrict__ x,
                                       float* __restrict__ y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float sum = 0.0f;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        for (int idx = row_start; idx < row_end; ++idx) {
            sum += values[idx] * x[col_idx[idx]];
        }
        y[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// 3. GPU Vector CSR Kernel: One warp (32 threads) per row with warp shuffle
// ---------------------------------------------------------------------------
__global__ void spmv_csr_vector_kernel(int num_rows,
                                       const int* __restrict__ row_ptr,
                                       const int* __restrict__ col_idx,
                                       const float* __restrict__ values,
                                       const float* __restrict__ x,
                                       float* __restrict__ y) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = global_tid >> 5;
    int lane = threadIdx.x & 31;

    if (warp_id < num_rows) {
        int row_start = row_ptr[warp_id];
        int row_end = row_ptr[warp_id + 1];
        float sum = 0.0f;

        // Strided coalesced reads across the 32 lanes of the warp
        for (int idx = row_start + lane; idx < row_end; idx += 32) {
            sum += values[idx] * x[col_idx[idx]];
        }

        // Warp-level butterfly reduction using registers only
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }

        if (lane == 0) {
            y[warp_id] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Matrix Builders
// ---------------------------------------------------------------------------
CSRMatrix build_4x4_example() {
    // 4x4 matrix matching Slide 1:
    // [ 10   0  20   0 ]
    // [  0  30   0  40 ]
    // [ 50   0  60  70 ]
    // [  0   0   0  80 ]
    CSRMatrix m;
    m.name = "Example_4x4";
    m.rows = 4;
    m.cols = 4;
    m.nnz = 8;
    m.row_ptr = {0, 2, 4, 7, 8};
    m.col_idx = {0, 2, 1, 3, 0, 2, 3, 3};
    m.values = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
    return m;
}

CSRMatrix generate_csr_from_lengths(const std::string& name, int rows, int cols,
                                    const std::vector<int>& row_lengths,
                                    unsigned int seed) {
    CSRMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.row_ptr.resize(rows + 1);
    m.row_ptr[0] = 0;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);

    size_t total_est = 0;
    for (int len : row_lengths) total_est += static_cast<size_t>(std::min(len, cols));
    m.col_idx.reserve(total_est);
    m.values.reserve(total_est);

    std::vector<int> cols_buf;
    for (int r = 0; r < rows; ++r) {
        int clamped_len = std::min(row_lengths[r], cols);
        cols_buf.clear();
        if (clamped_len == cols) {
            for (int c = 0; c < cols; ++c) cols_buf.push_back(c);
        } else if (clamped_len > 0) {
            // Stratified column sampling avoids duplicates while keeping irregular gathers
            double step = static_cast<double>(cols) / clamped_len;
            for (int k = 0; k < clamped_len; ++k) {
                int lo = static_cast<int>(k * step);
                int hi = std::max(lo, static_cast<int>((k + 1) * step) - 1);
                std::uniform_int_distribution<int> bin_dist(lo, hi);
                cols_buf.push_back(bin_dist(rng));
            }
            std::sort(cols_buf.begin(), cols_buf.end());
            cols_buf.erase(std::unique(cols_buf.begin(), cols_buf.end()),
                           cols_buf.end());
        }

        for (int c : cols_buf) {
            m.col_idx.push_back(c);
            m.values.push_back(val_dist(rng));
        }
        m.row_ptr[r + 1] = static_cast<int>(m.col_idx.size());
    }

    m.nnz = static_cast<int>(m.col_idx.size());
    return m;
}

CSRMatrix generate_uniform_csr(const std::string& name, int rows, int cols,
                               int target_row_len, unsigned int seed) {
    std::vector<int> lengths(rows, target_row_len);
    return generate_csr_from_lengths(name, rows, cols, lengths, seed);
}

CSRMatrix generate_skewed_csr(const std::string& name, int rows, int cols,
                              int short_len, int hub_len, int hub_stride,
                              unsigned int seed) {
    std::vector<int> lengths(rows);
    for (int r = 0; r < rows; ++r) {
        lengths[r] = (r % hub_stride == 0) ? hub_len : short_len;
    }
    return generate_csr_from_lengths(name, rows, cols, lengths, seed);
}

float compute_max_error(const std::vector<float>& ref,
                        const std::vector<float>& got) {
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        float err = std::fabs(ref[i] - got[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

// Effective CSR memory traffic (bytes):
// row_ptr (rows + 1) + col_idx (nnz) + values (nnz) + x (cols) + y (rows)
double compute_csr_bytes(int rows, int cols, int nnz) {
    return static_cast<double>(rows + 1) * sizeof(int) +
           static_cast<double>(nnz) * sizeof(int) +
           static_cast<double>(nnz) * sizeof(float) +
           static_cast<double>(cols) * sizeof(float) +
           static_cast<double>(rows) * sizeof(float);
}

std::vector<BenchmarkResult> benchmark_matrix(const CSRMatrix& mat,
                                              int warmup_iters,
                                              int timed_iters) {
    std::vector<BenchmarkResult> results;

    std::vector<float> h_x(mat.cols);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    for (int i = 0; i < mat.cols; ++i) h_x[i] = x_dist(rng);

    std::vector<float> h_y_cpu(mat.rows, 0.0f);
    std::vector<float> h_y_gpu(mat.rows, 0.0f);
    spmv_csr_cpu(mat, h_x, h_y_cpu);

    int *d_row_ptr = nullptr, *d_col_idx = nullptr;
    float *d_values = nullptr, *d_x = nullptr, *d_y = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (mat.rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, mat.nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values, mat.nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, mat.cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, mat.rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, mat.row_ptr.data(),
                          (mat.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, mat.col_idx.data(),
                          mat.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values, mat.values.data(),
                          mat.nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), mat.cols * sizeof(float),
                          cudaMemcpyHostToDevice));

    cudaEvent_t start_ev, stop_ev;
    CUDA_CHECK(cudaEventCreate(&start_ev));
    CUDA_CHECK(cudaEventCreate(&stop_ev));

    double avg_row_len = static_cast<double>(mat.nnz) / mat.rows;
    double sparsity_pct =
        100.0 * (1.0 - static_cast<double>(mat.nnz) /
                           (static_cast<double>(mat.rows) * mat.cols));
    double total_bytes = compute_csr_bytes(mat.rows, mat.cols, mat.nnz);
    const float tol = 1e-2f;

    auto record_metrics = [&](const std::string& kernel_name, float total_ms) {
        double avg_ms = static_cast<double>(total_ms) / timed_iters;
        double sec = avg_ms * 1e-3;
        double gflops = (2.0 * static_cast<double>(mat.nnz)) / (sec * 1e9);
        double gbps = total_bytes / (sec * 1e9);
        CUDA_CHECK(cudaMemcpy(h_y_gpu.data(), d_y, mat.rows * sizeof(float),
                              cudaMemcpyDeviceToHost));
        float max_err = compute_max_error(h_y_cpu, h_y_gpu);
        bool passed = (max_err <= tol);

        results.push_back({mat.name, mat.rows, mat.cols, mat.nnz, avg_row_len,
                           sparsity_pct, kernel_name, avg_ms, gflops, gbps,
                           max_err, passed});
    };

    // -----------------------------------------------------------------------
    // Kernel A: Scalar CSR (1 thread per row)
    // -----------------------------------------------------------------------
    {
        const int block = 256;
        const int grid = (mat.rows + block - 1) / block;

        CUDA_CHECK(cudaMemset(d_y, 0, mat.rows * sizeof(float)));
        for (int i = 0; i < warmup_iters; ++i) {
            spmv_csr_scalar_kernel<<<grid, block>>>(
                mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start_ev));
        for (int i = 0; i < timed_iters; ++i) {
            spmv_csr_scalar_kernel<<<grid, block>>>(
                mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
        }
        CUDA_CHECK(cudaEventRecord(stop_ev));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_ev, stop_ev));
        record_metrics("Scalar_CSR", elapsed_ms);
    }

    // -----------------------------------------------------------------------
    // Kernel B: Vector CSR (1 warp = 32 threads per row)
    // -----------------------------------------------------------------------
    {
        const int block = 256; // 8 warps per block
        const int warps_per_block = block / 32;
        const int grid = (mat.rows + warps_per_block - 1) / warps_per_block;

        CUDA_CHECK(cudaMemset(d_y, 0, mat.rows * sizeof(float)));
        for (int i = 0; i < warmup_iters; ++i) {
            spmv_csr_vector_kernel<<<grid, block>>>(
                mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start_ev));
        for (int i = 0; i < timed_iters; ++i) {
            spmv_csr_vector_kernel<<<grid, block>>>(
                mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
        }
        CUDA_CHECK(cudaEventRecord(stop_ev));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_ev, stop_ev));
        record_metrics("Vector_CSR", elapsed_ms);
    }

    // -----------------------------------------------------------------------
    // Kernel C: cuSPARSE Reference (cusparseSpMV)
    // -----------------------------------------------------------------------
#ifndef NO_CUSPARSE
    {
        cusparseHandle_t handle = nullptr;
        CUSPARSE_CHECK(cusparseCreate(&handle));

        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnVecDescr_t vecX = nullptr, vecY = nullptr;
        CUSPARSE_CHECK(cusparseCreateCsr(
            &matA, mat.rows, mat.cols, mat.nnz, d_row_ptr, d_col_idx, d_values,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
            CUDA_R_32F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, mat.cols, d_x, CUDA_R_32F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, mat.rows, d_y, CUDA_R_32F));

        const float alpha = 1.0f;
        const float beta = 0.0f;
        size_t buffer_size = 0;
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta,
            vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size));

        void* d_buffer = nullptr;
        if (buffer_size > 0) CUDA_CHECK(cudaMalloc(&d_buffer, buffer_size));

        CUDA_CHECK(cudaMemset(d_y, 0, mat.rows * sizeof(float)));
        for (int i = 0; i < warmup_iters; ++i) {
            CUSPARSE_CHECK(cusparseSpMV(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX,
                &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start_ev));
        for (int i = 0; i < timed_iters; ++i) {
            CUSPARSE_CHECK(cusparseSpMV(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX,
                &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
        }
        CUDA_CHECK(cudaEventRecord(stop_ev));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_ev, stop_ev));
        record_metrics("cuSPARSE", elapsed_ms);

        if (d_buffer) CUDA_CHECK(cudaFree(d_buffer));
        CUSPARSE_CHECK(cusparseDestroySpMat(matA));
        CUSPARSE_CHECK(cusparseDestroyDnVec(vecX));
        CUSPARSE_CHECK(cusparseDestroyDnVec(vecY));
        CUSPARSE_CHECK(cusparseDestroy(handle));
    }
#endif

    CUDA_CHECK(cudaEventDestroy(start_ev));
    CUDA_CHECK(cudaEventDestroy(stop_ev));
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));

    return results;
}

void verify_4x4_demo() {
    CSRMatrix ex = build_4x4_example();
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> y_cpu(4, 0.0f);
    spmv_csr_cpu(ex, x, y_cpu);

    std::cout << "=== Slide 1 Verification: 4x4 CSR Example ===\n";
    std::cout << "row_ptr: [";
    for (size_t i = 0; i < ex.row_ptr.size(); ++i)
        std::cout << ex.row_ptr[i] << (i + 1 < ex.row_ptr.size() ? ", " : "");
    std::cout << "]\ncol_idx: [";
    for (size_t i = 0; i < ex.col_idx.size(); ++i)
        std::cout << ex.col_idx[i] << (i + 1 < ex.col_idx.size() ? ", " : "");
    std::cout << "]\nvalues : [";
    for (size_t i = 0; i < ex.values.size(); ++i)
        std::cout << ex.values[i] << (i + 1 < ex.values.size() ? ", " : "");
    std::cout << "]\nx      : [1, 2, 3, 4]\ny_cpu  : [";
    for (size_t i = 0; i < y_cpu.size(); ++i)
        std::cout << y_cpu[i] << (i + 1 < y_cpu.size() ? ", " : "");
    std::cout << "]\n\n";
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU Device: " << prop.name
              << " (SM " << prop.major << "." << prop.minor << ")\n\n";

    verify_4x4_demo();

    // Test suite spanning short rows, medium rows, long rows, and skewed rows
    std::vector<CSRMatrix> suite;
    suite.push_back(generate_uniform_csr("Short_8", 16384, 16384, 8, 101));
    suite.push_back(generate_uniform_csr("Medium_32", 16384, 16384, 32, 102));
    suite.push_back(generate_uniform_csr("Long_128", 16384, 16384, 128, 103));
    suite.push_back(generate_uniform_csr("VeryLong_512", 8192, 8192, 512, 104));
    suite.push_back(generate_uniform_csr("DenseLike_1024", 8192, 8192, 1024, 105));
    suite.push_back(generate_skewed_csr("Skewed_Hub", 16384, 16384, 4, 2048, 64, 106));

    std::vector<BenchmarkResult> all_results;
    for (const auto& mat : suite) {
        auto res = benchmark_matrix(mat, /*warmup=*/5, /*timed=*/50);
        all_results.insert(all_results.end(), res.begin(), res.end());
    }

    // Print summary table
    std::cout << std::left << std::setw(16) << "Matrix"
              << std::right << std::setw(12) << "Size"
              << std::setw(11) << "NNZ"
              << std::setw(9) << "AvgRow"
              << std::setw(10) << "Sparsity%"
              << "  " << std::left << std::setw(12) << "Kernel"
              << std::right << std::setw(10) << "Time(ms)"
              << std::setw(10) << "GB/s"
              << std::setw(10) << "GFLOP/s"
              << std::setw(11) << "MaxErr"
              << "  Status\n";
    std::cout << std::string(120, '-') << "\n";

    std::ofstream csv("results.csv");
    csv << "matrix_name,rows,cols,nnz,avg_row_len,sparsity_pct,kernel,time_ms,"
           "gbps,gflops,max_err,status\n";

    for (const auto& r : all_results) {
        std::string size_str =
            std::to_string(r.rows) + "x" + std::to_string(r.cols);
        std::cout << std::left << std::setw(16) << r.matrix_name
                  << std::right << std::setw(12) << size_str
                  << std::setw(11) << r.nnz
                  << std::setw(9) << std::fixed << std::setprecision(1) << r.avg_row_len
                  << std::setw(10) << std::setprecision(3) << r.sparsity_pct
                  << "  " << std::left << std::setw(12) << r.kernel
                  << std::right << std::setw(10) << std::setprecision(4) << r.time_ms
                  << std::setw(10) << std::setprecision(2) << r.gbps
                  << std::setw(10) << std::setprecision(2) << r.gflops
                  << std::setw(11) << std::scientific << std::setprecision(2) << r.max_err
                  << "  " << (r.passed ? "PASS" : "FAIL") << "\n";

        csv << r.matrix_name << "," << r.rows << "," << r.cols << "," << r.nnz
            << "," << std::fixed << std::setprecision(2) << r.avg_row_len << ","
            << std::setprecision(4) << r.sparsity_pct << "," << r.kernel << ","
            << std::setprecision(6) << r.time_ms << ","
            << std::setprecision(4) << r.gbps << ","
            << std::setprecision(4) << r.gflops << ","
            << std::scientific << std::setprecision(3) << r.max_err << ","
            << (r.passed ? "PASS" : "FAIL") << "\n";
    }
    csv.close();
    std::cout << "\nSaved benchmark results to results.csv\n";
    return 0;
}
