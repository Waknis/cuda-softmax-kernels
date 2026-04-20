#ifndef CUDA_SOFTMAX_KERNELS_SOFTMAX_ONLINE_H
#define CUDA_SOFTMAX_KERNELS_SOFTMAX_ONLINE_H

#include <cstdint>

// C ABI for the hand-written online softmax kernels. Each launch runs
// row-wise softmax: output[r, :] = softmax(input[r, :]) for r in [0, rows).
// Contiguous row-major layout, inner dimension is the reduction axis.
//
// Return value: 0 on success, non-zero cudaError_t on failure. The caller can
// pass the error code to softmax_last_error() to get a human
// string for logging.

#ifdef __cplusplus
extern "C" {
#endif

int softmax_online_f32(const float* d_input,
                       float* d_output,
                       int64_t rows,
                       int64_t cols,
                       void* cuda_stream);

int softmax_online_f16(const void* d_input,
                       void* d_output,
                       int64_t rows,
                       int64_t cols,
                       void* cuda_stream);

// Naive three-pass softmax (max -> exp+sum -> divide). Same ABI, useful as a
// "what does a straightforward CUDA implementation do" baseline.
int softmax_naive_f32(const float* d_input,
                      float* d_output,
                      int64_t rows,
                      int64_t cols,
                      void* cuda_stream);

const char* softmax_last_error(int error_code);

#ifdef __cplusplus
}
#endif

#endif  // CUDA_SOFTMAX_KERNELS_SOFTMAX_ONLINE_H
