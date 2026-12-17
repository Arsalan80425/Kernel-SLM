import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (Matrix Multiplication)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Each thread computes one element of the output.
    # The thread id is the position in the output matrix.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (M * N + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the thread index within the block
    thread_idx = pid % block_size
    # Compute the row and column indices
    row = block_idx // N
    col = block_idx % N
    # Compute the offset in the output matrix
    off_C = row * strideC + col
    # Initialize the accumulator
    acc = tl.zeros((block_size,), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(K):
        # Compute the offset in A and B
        offA = row * strideA + k * strideA
        offB = k * strideB + col
        # Load the A and B elements
        a = tl.load(A + offA, mask=thread_idx < K, other=0.0)
        b = tl.load(B + offB, mask=thread_idx < K, other=0.0)
        # Multiply and accumulate
        acc += a * b
    # Store the result
    tl.store(C + off_C, acc, mask=thread_idx < M)

# Triton kernel for GroupNorm
@triton.jit
def group_norm_kernel(x, mean, var, gamma, beta, N, C, H, W, group_size, stride_x, stride_mean, stride_var, stride_gamma, stride_beta):
    # Each thread computes one element of the output.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (N * C * H * W + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the thread index within the block
    thread_idx = pid % block_size
    # Compute the position in the output matrix
    pos = block_idx * block_size + thread_idx
    # Compute the row, channel, height, and width indices
    row = pos // (C * H * W)
    channel = (pos // (H * W)) % C
    height = (pos // W) % H
    width = pos % W
    # Compute the offset in the input and output matrices
    off_x = row * stride_x + channel * H * W + height * W + width
    off_mean = row * stride_mean + channel
    off_var = row * stride_var + channel
    off_gamma = row * stride_gamma + channel
    off_beta = row * stride_beta + channel
    # Load the input value
    x_val = tl.load(x + off_x)
    # Load the mean and variance
    mean_val = tl.load(mean + off_mean)
    var_val = tl.load(var + off_var)
    # Load the gamma and beta
    gamma_val = tl.load(gamma + off_gamma)
    beta_val = tl.load(beta + off_beta)
    # Compute the normalized value
    norm_val = (x_val - mean_val) / tl.sqrt(var_val + 1e-5)
    # Apply gamma and beta
    out_val = norm_val * gamma_val + beta_val
    # Store the result
    tl.store(x + off_x, out_val)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, out, N, C, H, W, stride_x, stride_out):
    # Each thread computes one element of the output.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (N * C * H * W + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the thread index within the block
    thread_idx = pid % block_size
    # Compute the position in the output matrix
    pos = block_idx * block_size + thread_idx
    # Compute the row, channel, height, and width indices
    row = pos // (C * H * W)
    channel = (pos // (H * W)) % C
    height = (pos // W) % H
    width = pos % W
    # Compute the offset in the input and output matrices
    off_x = row * stride_x + channel * H * W + height * W + width
    off_out = row * stride_out + channel * H * W + height * W + width
    # Load the input value
    x_val = tl.load(x + off_x)
    # Compute the Swish activation
    out_val = x_val * tl.sigmoid(x_val)
    # Store the result
    tl.store(out + off_out, out_val)

# Triton kernel for Multiply with weight
@triton.jit
def multiply_kernel(x, weight, out, N, C, H, W, stride_x, stride_weight, stride_out):
    # Each thread computes one element of the output.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (N * C * H * W + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the thread index within the block
    thread_idx = pid % block_size
    # Compute the position in the output matrix
    pos = block_idx * block_size + thread_idx
    # Compute the row, channel, height, and width indices
    row = pos // (C * H * W)
    channel = (pos // (H * W)) % C
    height = (pos // W) % H
    width = pos % W
    # Compute the offset in the input, weight, and output matrices
    off_x = row * stride_x + channel * H * W + height * W + width
    off_weight = channel * W + width
    off_out = row * stride_out + channel * H * W + height * W + width
    # Load the input value and weight
    x_val = tl.load(x + off_x)
    weight_val = tl.load(weight + off_weight)
    # Multiply
    out_val = x_val * weight_val
    # Store the result
    tl.store(out + off_out, out_val)

# Custom CUDA C++ kernel for GEMM (Matrix Multiplication)
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <stdio.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = A[row * strideA + k];
            float b = B[k * strideB + col];
            acc += a * b;
        }
        C[row * strideC + col] = acc;
    }
}
"""

# Custom CUDA C++ kernel for GroupNorm
cpp_sources += """
__global__ void group_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, int N, int C, int H, int W, int group_size, int stride_x, int stride_mean, int stride_var, int stride_gamma, int stride_beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && channel < C) {
        float x_val = x[row * stride_x + channel * H * W];
        float mean_val = mean[row * stride_mean + channel];
        float var_val = var[row * stride_var + channel];
        float gamma_val = gamma[row * stride_gamma + channel];
        float beta_val = beta[row * stride_beta + channel];
        float norm_val = (x_val - mean_val) / sqrtf(var_val + 1e-5);
        float out_val = norm_val * gamma_val + beta_val;
        x[row * stride_x + channel * H * W] = out_val;
    }
}
"""

# Custom CUDA C++ kernel for Swish activation
cpp_sources += """
__global__ void swish_kernel(float* x, float* out, int N, int C, int H, int W, int stride_x, int stride_out) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && channel < C) {
        float x_val = x[row * stride_x + channel * H * W];
        float out_val = x_val * __sigmoidf(x_val);
        out[row * stride_out + channel * H * W] = out_val;
    }
}
"""

# Custom CUDA C++ kernel for Multiply with weight
cpp_sources += """
__global__ void multiply_kernel(float* x, float* weight, float* out, int N, int C, int H, int W, int stride_x, int stride_weight, int stride_out) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && channel < C) {
        float x_val = x[row * stride_x + channel * H * W];
        float weight_val = weight[channel * W + threadIdx.x];
        float out_val = x_val * weight_val;
        out[row * stride_out + channel * H * W] = out_val;
    }
}
"""

# Load the CUDA C++ kernels
cuda_kernel = load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    cuda_sources="",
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
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        # GEMM: (batch_size, in_features) -> (batch_size, out_features)
        batch_size = x.size(0)
        x = x.view(batch_size, self.in_features)
        # Allocate output
        out = torch.empty(batch_size, self.out_features, device=x.device, dtype=x.dtype)
        # Launch GEMM kernel
        grid = (self.out_features, self.in_features)
        block = (128, 128)
        cuda_kernel.gemm_kernel(
            x, x, out, self.out_features, self.out_features, self.in_features,
            x.stride(0), x.stride(0), out.stride(0), 1.0, 0.0,
            grid=grid, block=block
        )
        # GroupNorm: (batch_size, out_features) -> (batch_size, out_features)
        # Compute mean and variance
        mean = torch.empty(batch_size, self.out_features, device=x.device, dtype=x.dtype)
        var = torch.empty(batch_size, self.out_features, device=x.device, dtype=x.dtype)
        # Launch GroupNorm kernel
        grid = (batch_size, self.out_features)
        block = (128, 128)
        cuda_kernel.group_norm_kernel(
            out, mean, var, self.multiply_weight, self.multiply_weight, batch_size, self.out_features, 1, 1,
            self.num_groups, out.stride(0), mean.stride(0), var.stride(0), self.multiply_weight.stride(0), self.multiply_weight.stride(0),
            grid=grid, block=block
        )
        # Swish: (batch_size, out_features) -> (batch_size, out_features)
        # Launch Swish kernel
        grid = (batch_size, self.out_features)
        block = (128, 128)
        cuda_kernel.swish_kernel(
            out, out, batch_size, self.out_features, 1, 1,
            out.stride(0), out.stride(0),
            grid=grid, block=block
        )
        # Multiply with weight: (batch_size, out_features) -> (batch_size, out_features)
        # Launch Multiply kernel
        grid = (batch_size, self.out_features)
        block = (128, 128)
        cuda_kernel.multiply_kernel(
            out, self.multiply_weight, out, batch_size, self.out_features, 1, 1,
            out.stride(0), self.multiply_weight.stride(0), out.stride(0),
            grid=grid, block=block
        )
        # Final Swish: (batch_size, out_features) -> (batch_size, out_features)
        # Launch Swish kernel
        grid = (batch_size, self.out_features)
        block = (128, 128)
        cuda_kernel.swish_kernel(
            out, out, batch_size, self.out_features, 1, 1,
            out.stride(0), out.stride(0),
            grid=grid, block=block
        )
        return out