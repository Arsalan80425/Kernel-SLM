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
    # Compute the block's row and column indices
    for i in range(0, K, BLOCK_SIZE):
        a = tl.load(a_ptr + m + i * stride_ak, mask=tl.arange(0, BLOCK_SIZE) < K - i, other=0.0)
        b = tl.load(b_ptr + i * stride_bk, mask=tl.arange(0, BLOCK_SIZE) < K - i, other=0.0)
        c = tl.dot(a, b)
        tl.store(c_ptr + m + n * stride_cn, c)
        n += 1

# Triton kernel for group normalization (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def group_norm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    N, C, H, W,
    group_size,
    eps,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block's row and column indices
    for i in range(0, C, BLOCK_SIZE):
        # Load x values
        x = tl.load(x_ptr + n + i * H * W, mask=tl.arange(0, BLOCK_SIZE) < C - i, other=0.0)
        # Compute mean and variance
        mean = tl.sum(x) / (H * W)
        var = tl.sum((x - mean) * (x - mean)) / (H * W)
        # Normalize
        y = (x - mean) / tl.sqrt(var + eps)
        # Scale and shift
        y = y * tl.load(gamma_ptr + i) + tl.load(beta_ptr + i)
        # Store y values
        tl.store(y_ptr + n + i * H * W, y)

# Triton kernel for leaky ReLU (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def leaky_relu_kernel(
    x_ptr, y_ptr,
    N, C, H, W,
    negative_slope,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block's row and column indices
    for i in range(0, C, BLOCK_SIZE):
        # Load x values
        x = tl.load(x_ptr + n + i * H * W, mask=tl.arange(0, BLOCK_SIZE) < C - i, other=0.0)
        # Apply leaky ReLU
        y = tl.where(x >= 0, x, x * negative_slope)
        # Store y values
        tl.store(y_ptr + n + i * H * W, y)

# Triton kernel for element-wise addition (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def add_kernel(
    x_ptr, y_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block's row and column indices
    for i in range(0, C, BLOCK_SIZE):
        # Load x values
        x = tl.load(x_ptr + n + i * H * W, mask=tl.arange(0, BLOCK_SIZE) < C - i, other=0.0)
        # Add x to itself
        y = x + x
        # Store y values
        tl.store(y_ptr + n + i * H * W, y)

# Custom CUDA C++ kernel for matrix multiplication (BF16 input, FP32 accumulator, BF16 output)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(
    const half* a, const half* b, half* c,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        float a_val = __half2float(a[m + k * stride_ak]);
        float b_val = __half2float(b[k + n * stride_bk]);
        acc += a_val * b_val;
    }
    c[m + n * stride_cn] = __float2half(acc);
}
"""

# Custom CUDA C++ kernel for group normalization (BF16 input, FP32 accumulator, BF16 output)
cpp_sources += """
__global__ void group_norm_kernel(
    const half* x, const half* gamma, const half* beta, half* y,
    int N, int C, int H, int W,
    int group_size,
    float eps
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h = blockIdx.z * blockDim.z + threadIdx.z;
    int w = threadIdx.w;
    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < H * W; i++) {
        mean += __half2float(x[n + c * H * W + i]);
        var += (__half2float(x[n + c * H * W + i]) - mean) * (__half2float(x[n + c * H * W + i]) - mean);
    }
    mean /= (float)(H * W);
    var /= (float)(H * W);
    float std = sqrtf(var + eps);
    float gamma_val = __half2float(gamma[c]);
    float beta_val = __half2float(beta[c]);
    y[n + c * H * W + w] = __float2half((__half2float(x[n + c * H * W + w]) - mean) / std * gamma_val + beta_val);
}
"""

# Custom CUDA C++ kernel for leaky ReLU (BF16 input, FP32 accumulator, BF16 output)
cpp_sources += """
__global__ void leaky_relu_kernel(
    const half* x, half* y,
    int N, int C, int H, int W,
    float negative_slope
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h = blockIdx.z * blockDim.z + threadIdx.z;
    int w = threadIdx.w;
    float x_val = __half2float(x[n + c * H * W + w]);
    y[n + c * H * W + w] = __float2half(x_val >= 0 ? x_val : x_val * negative_slope);
}
"""

# Custom CUDA C++ kernel for element-wise addition (BF16 input, FP32 accumulator, BF16 output)
cpp_sources += """
__global__ void add_kernel(
    const half* x, half* y,
    int N, int C, int H, int W
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h = blockIdx.z * blockDim.z + threadIdx.z;
    int w = threadIdx.w;
    y[n + c * H * W + w] = __float2half(__half2float(x[n + c * H * W + w]) + __half2float(x[n + c * H * W + w]));
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "matmul_kernel",
        "group_norm_kernel",
        "leaky_relu_kernel",
        "add_kernel"
    ]
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_groups = num_groups
        self.eps = eps
        self.negative_slope = negative_slope

        # Register buffers for gamma and beta
        self.register_buffer('gamma', torch.ones(hidden_size, dtype=torch.bfloat16))
        self.register_buffer('beta', torch.zeros(hidden_size, dtype=torch.bfloat16))

    def forward(self, x):
        # Matrix multiplication (FC)
        # x: (batch_size, input_size) -> (batch_size, hidden_size)
        batch_size = x.shape[0]
        M = batch_size
        N = self.input_size
        K = self.hidden_size
        stride_am = N
        stride_ak = 1
        stride_bk = N
        stride_bn = 1
        stride_cm = self.hidden_size
        stride_cn = 1

        # Launch matmul kernel
        grid = (triton.cdiv(K, 128), 1, 1)
        matmul_kernel[grid](x, self.gamma, self.beta, x, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, 128)

        # Group normalization
        # x: (batch_size, hidden_size) -> (batch_size, hidden_size)
        N = batch_size
        C = self.hidden_size
        H = 1
        W = 1
        group_size = self.num_groups
        eps = self.eps

        # Launch group norm kernel
        grid = (triton.cdiv(C, 128), 1, 1)
        group_norm_kernel[grid](x, self.gamma, self.beta, x, N, C, H, W, group_size, eps, 128)

        # Leaky ReLU
        # x: (batch_size, hidden_size) -> (batch_size, hidden_size)
        negative_slope = self.negative_slope
        # Launch leaky_relu kernel
        grid = (triton.cdiv(C, 128), 1, 1)
        leaky_relu_kernel[grid](x, x, N, C, H, W, negative_slope, 128)

        # Element-wise addition (x + x)
        # x: (batch_size, hidden_size) -> (batch_size, hidden_size)
        # Launch add kernel
        grid = (triton.cdiv(C, 128), 1, 1)
        add_kernel[grid](x, x, N, C, H, W)

        return x