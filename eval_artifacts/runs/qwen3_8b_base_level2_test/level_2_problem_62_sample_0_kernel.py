import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ab, stride_cm, stride_cn, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block index
    block_m = pid // (triton.cdiv(N, BLOCK_SIZE))
    block_n = pid % (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block start indices
    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + m_start + k * stride_am, (BLOCK_SIZE,), None, 0)
        b = tl.load(B + k * stride_ab + n_start, None, (BLOCK_SIZE,), 0)
        acc += tl.dot(a, b)
    # Write the result
    tl.store(C + m_start + n_start * stride_cm, acc)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(x, mean, var, gamma, beta, output, M, N, G, eps, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block index
    block_m = pid // (triton.cdiv(N, BLOCK_SIZE))
    block_n = pid % (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block start indices
    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    # Compute the group index
    group_idx = (m_start // G) * G + n_start
    # Compute the offset in the mean and variance arrays
    mean_offset = group_idx
    var_offset = group_idx
    # Compute the offset in the input and output arrays
    x_offset = m_start + n_start * M
    output_offset = x_offset
    # Load the input values
    x_vals = tl.load(x + x_offset, (BLOCK_SIZE,), None, 0)
    # Compute the mean and variance
    mean_val = tl.sum(x_vals) / BLOCK_SIZE
    var_val = tl.sum((x_vals - mean_val) ** 2) / BLOCK_SIZE
    # Store the mean and variance
    tl.store(mean + mean_offset, mean_val)
    tl.store(var + var_offset, var_val)
    # Normalize the input
    x_norm = (x_vals - mean_val) / tl.sqrt(var_val + eps)
    # Apply gamma and beta
    x_norm = x_norm * gamma + beta
    # Store the output
    tl.store(output + output_offset, x_norm)

# Triton kernel for leaky ReLU
@triton.jit
def leaky_relu_kernel(x, output, N, negative_slope, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block index
    block_n = pid // (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block start index
    n_start = block_n * BLOCK_SIZE
    # Load the input values
    x_vals = tl.load(x + n_start, (BLOCK_SIZE,), None, 0)
    # Apply the leaky ReLU
    x_vals = tl.where(x_vals > 0, x_vals, x_vals * negative_slope)
    # Store the output
    tl.store(output + n_start, x_vals)

# Triton kernel for element-wise addition
@triton.jit
def add_kernel(x, y, output, N, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    # Compute the block index
    block_n = pid // (triton.cdiv(N, BLOCK_SIZE))
    # Compute the block start index
    n_start = block_n * BLOCK_SIZE
    # Load the input values
    x_vals = tl.load(x + n_start, (BLOCK_SIZE,), None, 0)
    y_vals = tl.load(y + n_start, (BLOCK_SIZE,), None, 0)
    # Add the values
    output_vals = x_vals + y_vals
    # Store the output
    tl.store(output + n_start, output_vals)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = val;
}
"""

# Custom CUDA C++ kernel for group normalization
cpp_sources += """
__global__ void group_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, float* output, int M, int N, int G, float eps) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int group_idx = (row / G) * G + col;
    float mean_val = mean[group_idx];
    float var_val = var[group_idx];
    float x_norm = (x[row * N + col] - mean_val) / sqrt(var_val + eps);
    output[row * N + col] = x_norm * gamma[group_idx] + beta[group_idx];
}
"""

# Custom CUDA C++ kernel for leaky ReLU
cpp_sources += """
__global__ void leaky_relu_kernel(float* x, float* output, int N, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = (x[idx] > 0) ? x[idx] : x[idx] * negative_slope;
}
"""

# Custom CUDA C++ kernel for element-wise addition
cpp_sources += """
__global__ void add_kernel(float* x, float* y, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = x[idx] + y[idx];
}
"""

# Load the CUDA C++ kernels
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["matmul_kernel", "group_norm_kernel", "leaky_relu_kernel", "add_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_groups = num_groups
        self.eps = eps
        self.negative_slope = negative_slope
        # Initialize weights and biases
        self.weight = torch.nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = torch.nn.Parameter(torch.randn(hidden_size))
        self.gamma = torch.nn.Parameter(torch.randn(hidden_size))
        self.beta = torch.nn.Parameter(torch.randn(hidden_size))
        # Initialize mean and variance buffers
        self.register_buffer('mean', torch.zeros(hidden_size))
        self.register_buffer('var', torch.zeros(hidden_size))
        # Initialize output buffer
        self.register_buffer('output', torch.zeros(hidden_size))

    def forward(self, x):
        # Matrix multiplication
        M = x.size(0)
        N = self.input_size
        K = self.hidden_size
        # Allocate output buffer
        output = torch.empty(M, K, device=x.device, dtype=x.dtype)
        # Launch matrix multiplication kernel
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](x, self.weight, output, M, N, K, N, K, K, 128)
        # Group normalization
        # Compute mean and variance
        mean = torch.zeros(self.hidden_size, device=x.device, dtype=x.dtype)
        var = torch.zeros(self.hidden_size, device=x.device, dtype=x.dtype)
        # Launch group normalization kernel
        grid = (triton.cdiv(self.hidden_size, 128),)
        group_norm_kernel[grid](output, mean, var, self.gamma, self.beta, output, M, N, self.num_groups, self.eps, 128)
        # Leaky ReLU
        # Launch leaky ReLU kernel
        grid = (triton.cdiv(self.hidden_size, 128),)
        leaky_relu_kernel[grid](output, output, self.hidden_size, self.negative_slope, 128)
        # Element-wise addition
        # Launch add kernel
        grid = (triton.cdiv(self.hidden_size, 128),)
        add_kernel[grid](output, output, output, self.hidden_size)
        return output