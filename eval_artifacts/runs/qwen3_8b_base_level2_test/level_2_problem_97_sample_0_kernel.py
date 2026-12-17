import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ab, stride_cm, stride_cn, scale):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the block index
    block_idx = pid // num_block
    # Compute the row and column indices
    row = block_idx // num_block
    col = block_idx % num_block
    # Compute the offset in the matrix
    offset = row * stride_cm + col * stride_cn
    # Load A and B
    a = tl.load(A + row * stride_am + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < K)
    b = tl.load(B + col * stride_ab + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < K)
    # Compute the dot product
    c = tl.dot(a, b)
    # Scale the result
    c = c * scale
    # Store the result
    tl.store(C + offset, c)

# Triton kernel for batch normalization
@triton.jit
def batchnorm_kernel(x, mean, var, gamma, beta, out, M, N, stride_x, stride_out, eps):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the block index
    block_idx = pid // num_block
    # Compute the row and column indices
    row = block_idx // num_block
    col = block_idx % num_block
    # Compute the offset in the matrix
    offset = row * stride_x + col
    # Load x
    x_val = tl.load(x + offset)
    # Compute normalized value
    x_norm = (x_val - mean[row]) / tl.sqrt(var[row] + eps)
    # Apply gamma and beta
    out_val = x_norm * gamma[row] + beta[row]
    # Store the result
    tl.store(out + offset, out_val)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, out, M, N, stride_x, stride_out):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the block index
    block_idx = pid // num_block
    # Compute the row and column indices
    row = block_idx // num_block
    col = block_idx % num_block
    # Compute the offset in the matrix
    offset = row * stride_x + col
    # Load x
    x_val = tl.load(x + offset)
    # Compute Swish
    out_val = x_val * tl.sigmoid(x_val)
    # Store the result
    tl.store(out + offset, out_val)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col];
    }
    val *= scale;
    C[row * N + col] = val;
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batchnorm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, float* out, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float x_val = x[row * N + col];
    float x_norm = (x_val - mean[row]) / sqrtf(var[row] + 1e-5f);
    out[row * N + col] = x_norm * gamma[row] + beta[row];
}
"""

# Custom CUDA C++ kernel for Swish activation
cpp_sources += """
__global__ void swish_kernel(float* x, float* out, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float x_val = x[row * N + col];
    out[row * N + col] = x_val * __sigmoidf(x_val);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["matmul_kernel", "batchnorm_kernel", "swish_kernel"],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum
        self.bias_shape = bias_shape
        self.divide_value = divide_value
        self.gamma = nn.Parameter(torch.randn(out_features))
        self.beta = nn.Parameter(torch.randn(out_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Matrix multiplication
        M, K = x.shape
        N = self.out_features
        # Allocate output
        out_matmul = torch.empty((M, N), device=x.device, dtype=x.dtype)
        # Launch matmul kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](x, x, out_matmul, M, N, K, x.stride(0), x.stride(1), out_matmul.stride(0), out_matmul.stride(1), 1.0)
        # Batch normalization
        out_bn = torch.empty((M, N), device=x.device, dtype=x.dtype)
        # Launch batchnorm kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        batchnorm_kernel[grid](out_matmul, torch.zeros(M, device=x.device), torch.ones(M, device=x.device), self.gamma, self.beta, out_bn, M, N)
        # Bias addition
        out_bias = out_bn + self.bias
        # Division
        out_div = out_bias / self.divide_value
        # Swish activation
        out_swish = torch.empty((M, N), device=x.device, dtype=x.dtype)
        # Launch swish kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        swish_kernel[grid](out_div, out_swish, M, N)
        return out_swish