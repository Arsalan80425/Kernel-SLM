import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (Matrix Multiplication)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the row and column indices
    row = pid // N
    col = pid % N
    # Initialize accumulator
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(0, K, BLOCK):
        a = tl.load(A + row * strideA + k, mask=k + BLOCK < K, other=0.0)
        b = tl.load(B + k * strideB + col, mask=k + BLOCK < K, other=0.0)
        acc += tl.dot(a, b)
    # Write the result
    tl.store(C + row * strideC + col, acc * scale)

# Triton kernel for GroupNorm
@triton.jit
def group_norm_kernel(x, mean, var, gamma, beta, N, C, H, W, group_size, stride_x, stride_mean, stride_var, stride_gamma, stride_beta):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the row and column indices
    row = pid // (C * H * W)
    col = (pid % (C * H * W)) // (H * W)
    pos = pid % (H * W)
    # Load x
    x_val = tl.load(x + row * stride_x + col * H * W + pos, dtype=tl.float32)
    # Compute mean and var
    mean_val = tl.load(mean + row * stride_mean + col, dtype=tl.float32)
    var_val = tl.load(var + row * stride_var + col, dtype=tl.float32)
    # Compute gamma and beta
    gamma_val = tl.load(gamma + row * stride_gamma + col, dtype=tl.float32)
    beta_val = tl.load(beta + row * stride_beta + col, dtype=tl.float32)
    # Normalize
    x_norm = (x_val - mean_val) / tl.sqrt(var_val + 1e-5)
    # Apply gamma and beta
    x_norm = x_norm * gamma_val + beta_val
    # Store result
    tl.store(x + row * stride_x + col * H * W + pos, x_norm)

# Triton kernel for Swish
@triton.jit
def swish_kernel(x, y, N, stride_x, stride_y):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the row and column indices
    row = pid // N
    col = pid % N
    # Load x
    x_val = tl.load(x + row * stride_x + col, dtype=tl.float32)
    # Compute y = x * sigmoid(x)
    y_val = x_val * tl.sigmoid(x_val)
    # Store result
    tl.store(y + row * stride_y + col, y_val)

# Triton kernel for Multiply
@triton.jit
def multiply_kernel(x, y, N, stride_x, stride_y):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(0)
    # Compute the row and column indices
    row = pid // N
    col = pid % N
    # Load x
    x_val = tl.load(x + row * stride_x + col, dtype=tl.float32)
    # Multiply with weight
    y_val = x_val * tl.load(y + row * stride_y + col, dtype=tl.float32)
    # Store result
    tl.store(y + row * stride_y + col, y_val)

# Custom CUDA C++ kernel for GEMM (Matrix Multiplication)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[row * strideA + k] * B[k * strideB + col];
    }
    C[row * strideC + col] = acc * scale;
}
"""

# Custom CUDA C++ kernel for GroupNorm
cpp_sources += """
__global__ void group_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, int N, int C, int H, int W, int group_size, int stride_x, int stride_mean, int stride_var, int stride_gamma, int stride_beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    int pos = blockIdx.z * blockDim.z + threadIdx.z;
    if (row >= N || col >= C || pos >= H * W) return;
    float x_val = x[row * stride_x + col * H * W + pos];
    float mean_val = mean[row * stride_mean + col];
    float var_val = var[row * stride_var + col];
    float gamma_val = gamma[row * stride_gamma + col];
    float beta_val = beta[row * stride_beta + col];
    float x_norm = (x_val - mean_val) / sqrtf(var_val + 1e-5);
    x_norm = x_norm * gamma_val + beta_val;
    x[row * stride_x + col * H * W + pos] = x_norm;
}
"""

# Custom CUDA C++ kernel for Swish
cpp_sources += """
__global__ void swish_kernel(float* x, float* y, int N, int stride_x, int stride_y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    float x_val = x[row * stride_x + col];
    float y_val = x_val * (float)(1.0f / (1.0f + expf(-x_val)));
    y[row * stride_y + col] = y_val;
}
"""

# Custom CUDA C++ kernel for Multiply
cpp_sources += """
__global__ void multiply_kernel(float* x, float* y, int N, int stride_x, int stride_y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    float x_val = x[row * stride_x + col];
    float y_val = x_val * y[row * stride_y + col];
    y[row * stride_y + col] = y_val;
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel", "group_norm_kernel", "swish_kernel", "multiply_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.multiply_weight_shape = multiply_weight_shape
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape, dtype=torch.float32))

    def forward(self, x):
        # GEMM: (batch_size, in_features) -> (batch_size, out_features)
        batch_size = x.size(0)
        x = x.view(batch_size, self.in_features)
        x = x.to(torch.float32)
        x = x.contiguous()
        # Launch GEMM kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128))
        gemm_kernel[grid](x, self.gemm.weight, x, self.out_features, self.out_features, self.in_features, x.stride(0), x.stride(0), x.stride(0), 1.0)
        # GroupNorm: (batch_size, out_features) -> (batch_size, out_features)
        # Compute mean and var
        mean = torch.zeros((batch_size, self.out_features), dtype=torch.float32, device=x.device)
        var = torch.zeros((batch_size, self.out_features), dtype=torch.float32, device=x.device)
        # Launch GroupNorm kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128))
        group_norm_kernel[grid](x, mean, var, self.group_norm.weight, self.group_norm.bias, batch_size, self.out_features, 1, 1, self.num_groups, x.stride(0), mean.stride(0), var.stride(0), self.group_norm.weight.stride(0), self.group_norm.bias.stride(0))
        # Swish: (batch_size, out_features) -> (batch_size, out_features)
        y = torch.zeros_like(x)
        # Launch Swish kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128))
        swish_kernel[grid](x, y, self.out_features, x.stride(0), y.stride(0))
        # Multiply: (batch_size, out_features) -> (batch_size, out_features)
        # Launch Multiply kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128))
        multiply_kernel[grid](y, y, self.out_features, y.stride(0), y.stride(0))
        # Swish: (batch_size, out_features) -> (batch_size, out_features)
        # Launch Swish kernel
        grid = (triton.cdiv(self.out_features, 128), triton.cdiv(self.out_features, 128))
        swish_kernel[grid](y, y, self.out_features, y.stride(0), y.stride(0))
        # Cast back to original dtype
        return y.to(x.dtype)