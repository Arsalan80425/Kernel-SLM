import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (BF16 input, FP32 accumulator, BF16 output)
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

# Triton kernel for adding a value (BF16 input, BF16 output)
@triton.jit
def add_value_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N,
    stride_am, stride_an,
    stride_bm, stride_bn,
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
    # Load the A matrix block
    a = tl.load(a_ptr + m + n * stride_an, None, (block_m, BLOCK_SIZE))
    # Load the B matrix block
    b = tl.load(b_ptr + n * stride_bn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Compute the addition
    c = a + b
    # Store the result
    tl.store(c_ptr + m + n * stride_cn, c, None)

# Triton kernel for Swish activation (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def swish_kernel(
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
    # Load the X matrix block
    x = tl.load(x_ptr + m + n * stride_xn, None, (block_m, BLOCK_SIZE))
    # Compute the Swish activation
    y = x * tl.sigmoid(x)
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Triton kernel for Tanh activation (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def tanh_kernel(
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
    # Load the X matrix block
    x = tl.load(x_ptr + m + n * stride_xn, None, (block_m, BLOCK_SIZE))
    # Compute the Tanh activation
    y = tl.tanh(x)
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Triton kernel for GELU activation (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def gelu_kernel(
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
    # Load the X matrix block
    x = tl.load(x_ptr + m + n * stride_xn, None, (block_m, BLOCK_SIZE))
    # Compute the GELU activation
    y = 0.5 * x * (1 + tl.erf(x / tl.sqrt(2)))
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Triton kernel for Hardtanh activation (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def hardtanh_kernel(
    x_ptr, y_ptr,
    M, N,
    min_val, max_val,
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
    # Load the X matrix block
    x = tl.load(x_ptr + m + n * stride_xn, None, (block_m, BLOCK_SIZE))
    # Compute the Hardtanh activation
    y = tl.where(x < min_val, min_val, x)
    y = tl.where(x > max_val, max_val, y)
    # Store the result
    tl.store(y_ptr + m + n * stride_yn, y, None)

# Custom CUDA C++ kernel for matrix multiplication (BF16 input, FP32 accumulator, BF16 output)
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

    float acc[BLOCK_SIZE];
    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float a_val[BLOCK_SIZE][BLOCK_SIZE];
        float b_val[BLOCK_SIZE][BLOCK_SIZE];
        for (int i = 0; i < BLOCK_SIZE; i++) {
            for (int j = 0; j < BLOCK_SIZE; j++) {
                a_val[i][j] = __half2float(a[(m + i) * stride_am + (k + j) * stride_ak]);
                b_val[i][j] = __half2float(b[(k + i) * stride_bk + (n + j) * stride_bn]);
            }
        }
        for (int i = 0; i < BLOCK_SIZE; i++) {
            for (int j = 0; j < BLOCK_SIZE; j++) {
                acc[j] += a_val[i][j] * b_val[i][j];
            }
        }
    }
    for (int j = 0; j < BLOCK_SIZE; j++) {
        c[(m + j) * stride_cm + n * stride_cn] = __float2half(acc[j]);
    }
}
"""

# Custom CUDA C++ kernel for adding a value (BF16 input, BF16 output)
cpp_sources += """
__global__ void add_value_kernel(
    const half* a, const half* b, half* c,
    int M, int N,
    int stride_am, int stride_an,
    int stride_bm, int stride_bn,
    int stride_cm, int stride_cn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;

    for (int i = 0; i < BLOCK_SIZE; i++) {
        c[(m + i) * stride_cm + n * stride_cn] = __half2float(a[(m + i) * stride_am + n * stride_an]) + __half2float(b[n * stride_bn]);
        c[(m + i) * stride_cm + n * stride_cn] = __float2half(c[(m + i) * stride_cm + n * stride_cn]);
    }
}
"""

# Custom CUDA C++ kernel for Swish activation (BF16 input, BF16 output)
cpp_sources += """
__global__ void swish_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;

    for (int i = 0; i < BLOCK_SIZE; i++) {
        float x_val = __half2float(x[(m + i) * stride_xm + n * stride_xn]);
        float sigmoid = 1.0f / (1.0f + expf(-x_val));
        y[(m + i) * stride_ym + n * stride_yn] = __float2half(x_val * sigmoid);
    }
}
"""

# Custom CUDA C++ kernel for Tanh activation (BF16 input, BF16 output)
cpp_sources += """
__global__ void tanh_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;

    for (int i = 0; i < BLOCK_SIZE; i++) {
        float x_val = __half2float(x[(m + i) * stride_xm + n * stride_xn]);
        y[(m + i) * stride_ym + n * stride_yn] = __float2half(tanhf(x_val));
    }
}
"""

# Custom CUDA C++ kernel for GELU activation (BF16 input, BF16 output)
cpp_sources += """
__global__ void gelu_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;

    for (int i = 0; i < BLOCK_SIZE; i++) {
        float x_val = __half2float(x[(m + i) * stride_xm + n * stride_xn]);
        float erf_val = erff(x_val / sqrtf(2.0f));
        y[(m + i) * stride_ym + n * stride_yn] = __float2half(0.5f * x_val * (1.0f + erf_val));
    }
}
"""

# Custom CUDA C++ kernel for Hardtanh activation (BF16 input, BF16 output)
cpp_sources += """
__global__ void hardtanh_kernel(
    const half* x, half* y,
    int M, int N,
    float min_val, float max_val,
    int stride_xm, int stride_xn,
    int stride_ym, int stride_yn,
    int BLOCK_SIZE
) {
    int m = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int n = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    if (m >= M || n >= N) return;

    for (int i = 0; i < BLOCK_SIZE; i++) {
        float x_val = __half2float(x[(m + i) * stride_xm + n * stride_xn]);
        float y_val = x_val;
        if (x_val < min_val) y_val = min_val;
        if (x_val > max_val) y_val = max_val;
        y[(m + i) * stride_ym + n * stride_yn] = __float2half(y_val);
    }
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "matmul_kernel",
        "add_value_kernel",
        "swish_kernel",
        "tanh_kernel",
        "gelu_kernel",
        "hardtanh_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.add_value = nn.Parameter(torch.randn(add_value_shape).bfloat16())

    def forward(self, x):
        # Ensure input is BF16
        x = x.bfloat16()
        # Matrix multiplication
        M, N, K = x.shape[0], self.out_features, self.in_features
        # Launch matmul kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](x, self.add_value, x, M, N, K, x.stride(0), x.stride(1), self.add_value.stride(0), self.add_value.stride(1), x.stride(0), x.stride(1), 128)
        # Add value
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        add_value_kernel[grid](x, self.add_value, x, M, N, x.stride(0), x.stride(1), self.add_value.stride(0), self.add_value.stride(1), x.stride(0), x.stride(1), 128)
        # Swish activation
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        swish_kernel[grid](x, x, M, N, x.stride(0), x.stride(1), x.stride(0), x.stride(1), 128)
        # Tanh activation
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        tanh_kernel[grid](x, x, M, N, x.stride(0), x.stride(1), x.stride(0), x.stride(1), 128)
        # GELU activation
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        gelu_kernel[grid](x, x, M, N, x.stride(0), x.stride(1), x.stride(0), x.stride(1), 128)
        # Hardtanh activation
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        hardtanh_kernel[grid](x, x, M, N, -1.0, 1.0, x.stride(0), x.stride(1), x.stride(0), x.stride(1), 128)
        # Cast back to original dtype
        return x.to(x.dtype)