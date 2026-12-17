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
    # Compute the block position in the matrix
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    # Compute the block start indices
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the matrix dimensions
    for k in range(0, K, BLOCK_SIZE):
        a = tl.load(A + block_start_m + k * stride_am, None, (BLOCK_SIZE, BLOCK_SIZE))
        b = tl.load(B + k * stride_ab + block_start_n, None, (BLOCK_SIZE, BLOCK_SIZE))
        acc += tl.dot(a, b)
    # Write the result to the output matrix
    tl.store(C + block_start_m * stride_cm + block_start_n, acc)

# Triton kernel for adding a value
@triton.jit
def add_value_kernel(x, value, out, M, N, stride_xm, stride_xn, stride_outm, stride_outn, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the block of x
    x_block = tl.load(x + block_start_m * stride_xm + block_start_n * stride_xn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Load the value
    value_block = tl.load(value + block_start_n, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Add the value
    out_block = x_block + value_block
    # Write the result to the output
    tl.store(out + block_start_m * stride_outm + block_start_n * stride_outn, out_block)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, out, M, N, stride_xm, stride_xn, stride_outm, stride_outn, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the block of x
    x_block = tl.load(x + block_start_m * stride_xm + block_start_n * stride_xn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Compute Swish: x * sigmoid(x)
    sig_x = tl.sigmoid(x_block)
    out_block = x_block * sig_x
    # Write the result to the output
    tl.store(out + block_start_m * stride_outm + block_start_n * stride_outn, out_block)

# Triton kernel for Tanh activation
@triton.jit
def tanh_kernel(x, out, M, N, stride_xm, stride_xn, stride_outm, stride_outn, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the block of x
    x_block = tl.load(x + block_start_m * stride_xm + block_start_n * stride_xn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Compute Tanh
    out_block = tl.tanh(x_block)
    # Write the result to the output
    tl.store(out + block_start_m * stride_outm + block_start_n * stride_outn, out_block)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(x, out, M, N, stride_xm, stride_xn, stride_outm, stride_outn, BLOCK_SIZE):
    pid = tl.program_id(0)
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the block of x
    x_block = tl.load(x + block_start_m * stride_xm + block_start_n * stride_xn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Compute GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    erf_x = tl.erf(x_block / tl.sqrt(tl.float32(2)))
    out_block = x_block * (tl.float32(0.5) * (tl.float32(1) + erf_x))
    # Write the result to the output
    tl.store(out + block_start_m * stride_outm + block_start_n * stride_outn, out_block)

# Triton kernel for Hardtanh activation
@triton.jit
def hardtanh_kernel(x, out, M, N, stride_xm, stride_xn, stride_outm, stride_outn, BLOCK_SIZE, min_val, max_val):
    pid = tl.program_id(0)
    block_m = pid // (tl.num_programs(0) // tl.num_programs(1))
    block_n = pid % (tl.num_programs(0) // tl.num_programs(1))
    block_start_m = block_m * BLOCK_SIZE
    block_start_n = block_n * BLOCK_SIZE
    # Load the block of x
    x_block = tl.load(x + block_start_m * stride_xm + block_start_n * stride_xn, None, (BLOCK_SIZE, BLOCK_SIZE))
    # Clamp the values
    out_block = tl.clamp(x_block, min_val, max_val)
    # Write the result to the output
    tl.store(out + block_start_m * stride_outm + block_start_n * stride_outn, out_block)

# Custom CUDA C++ extension for matrix multiplication
cpp_sources = """
#include <torch/extension.h>
#include <ATen/ATen.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float val = 0.0f;
        for (int k = 0; k < K; ++k) {
            val += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = val;
    }
}
"""

cuda_sources = """
#include <torch/extension.h>
#include <ATen/ATen.h>

__global__ void add_value_kernel(float* x, float* value, float* out, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        out[row * N + col] = x[row * N + col] + value[col];
    }
}
"""

# Load the CUDA C++ extension
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["matmul_kernel", "add_value_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.add_value_shape = add_value_shape
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        # Matrix multiplication
        M, K = x.shape[0], x.shape[1]
        N = self.out_features
        C = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](x, self.add_value, C, M, N, K, x.stride(0), x.stride(1), C.stride(0), C.stride(1), 128)
        
        # Add value
        D = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        add_value_kernel[grid](C, self.add_value, D, M, N, C.stride(0), C.stride(1), D.stride(0), D.stride(1), 128)
        
        # Swish
        E = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        swish_kernel[grid](D, E, M, N, D.stride(0), D.stride(1), E.stride(0), E.stride(1), 128)
        
        # Tanh
        F = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        tanh_kernel[grid](E, F, M, N, E.stride(0), E.stride(1), F.stride(0), F.stride(1), 128)
        
        # GELU
        G = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        gelu_kernel[grid](F, G, M, N, F.stride(0), F.stride(1), G.stride(0), G.stride(1), 128)
        
        # Hardtanh
        H = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        hardtanh_kernel[grid](G, H, M, N, G.stride(0), G.stride(1), H.stride(0), H.stride(1), 128, -1.0f, 1.0f)
        
        return H