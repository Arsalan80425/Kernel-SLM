import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (BF16 input, FP32 accumulation, BF16 output)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block size
    block_m = min(BLOCK_SIZE, M - m)
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the columns of B
    for k in range(0, K, BLOCK_SIZE):
        # Load the A matrix block
        a = tl.load(a_ptr + m + k * stride_ak, None, (block_m, BLOCK_SIZE))
        # Load the B matrix block
        b = tl.load(b_ptr + k * stride_bk + n * stride_bn, None, (BLOCK_SIZE, BLOCK_SIZE))
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(c_ptr + m + n * stride_cn, acc, None)

# Triton kernel for dropout
@triton.jit
def dropout_kernel(
    x_ptr, y_ptr, mask_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    stride_maskm, stride_maskn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block size
    block_m = min(BLOCK_SIZE, M - m)
    # Compute the dropout mask
    mask = tl.load(mask_ptr + m + n * stride_maskn, None, (block_m, BLOCK_SIZE))
    # Load the input
    x = tl.load(x_ptr + m + n * stride_xn, None, (block_m, BLOCK_SIZE))
    # Apply dropout
    y = x * mask
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(
    x_ptr, y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block size
    block_m = min(BLOCK_SIZE, M - m)
    # Compute the max value in the block
    max_val = tl.max(x_ptr + m + n * stride_xn, axis=1)
    # Subtract the max value
    x = x_ptr + m + n * stride_xn
    x -= max_val
    # Compute the exponential
    exp_x = tl.exp(x)
    # Compute the sum of the exponential
    sum_exp = tl.sum(exp_x, axis=1)
    # Compute the softmax
    y = exp_x / sum_exp
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Custom CUDA C++ kernel for matrix multiplication (BF16 input, FP32 accumulation, BF16 output)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(
    const half* a, const half* b, half* c,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float a_val = __half2float(a[m + k * stride_ak]);
        float b_val = __half2float(b[k * stride_bk + n * stride_bn]);
        acc += a_val * b_val;
    }
    c[m + n * stride_cn] = __float2half(acc);
}
"""

# Custom CUDA C++ kernel for dropout
cpp_sources += """
__global__ void dropout_kernel(
    const half* x, half* y, const half* mask,
    int M, int N,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int stride_maskm, int stride_maskn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;
    float x_val = __half2float(x[m + n * stride_xn]);
    float mask_val = __half2float(mask[m + n * stride_maskn]);
    y[m + n * stride_yn] = __float2half(x_val * mask_val);
}
"""

# Custom CUDA C++ kernel for softmax
cpp_sources += """
__global__ void softmax_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;
    float max_val = -INFINITY;
    for (int k = 0; k < N; k++) {
        float x_val = __half2float(x[m + k * stride_xn]);
        if (x_val > max_val) max_val = x_val;
    }
    float sum_exp = 0.0f;
    for (int k = 0; k < N; k++) {
        float x_val = __half2float(x[m + k * stride_xn]);
        float exp_val = expf(x_val - max_val);
        sum_exp += exp_val;
    }
    for (int k = 0; k < N; k++) {
        float x_val = __half2float(x[m + k * stride_xn]);
        float exp_val = expf(x_val - max_val);
        y[m + k * stride_yn] = __float2half(exp_val / sum_exp);
    }
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel", "dropout_kernel", "softmax_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout_p = dropout_p
        self.register_buffer("dropout_mask", torch.ones(1, 1, dtype=torch.bfloat16))

    def forward(self, x):
        # Matrix multiplication
        M, N = x.shape
        K = self.in_features
        C = self.out_features
        # Allocate output
        y = torch.empty(M, C, dtype=x.dtype, device=x.device)
        # Launch matmul kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(C, 128))
        matmul_kernel[grid](x, self.weight, y, M, C, K, x.stride(0), x.stride(1), self.weight.stride(0), self.weight.stride(1), y.stride(0), y.stride(1), 128)
        # Dropout
        # Allocate dropout output
        z = torch.empty(M, C, dtype=x.dtype, device=x.device)
        # Launch dropout kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(C, 128))
        dropout_kernel[grid](y, z, self.dropout_mask, M, C, y.stride(0), y.stride(1), z.stride(0), z.stride(1), self.dropout_mask.stride(0), self.dropout_mask.stride(1), 128)
        # Softmax
        # Allocate softmax output
        out = torch.empty(M, C, dtype=x.dtype, device=x.device)
        # Launch softmax kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(C, 128))
        softmax_kernel[grid](z, out, M, C, z.stride(0), z.stride(1), out.stride(0), out.stride(1), 128)
        return out