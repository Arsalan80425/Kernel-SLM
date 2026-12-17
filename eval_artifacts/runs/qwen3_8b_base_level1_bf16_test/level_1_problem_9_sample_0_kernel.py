import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE: tl.constexpr):
    # Each thread computes a single element of the output
    pid = tl.program_id(axis=0)
    # Compute the block's starting row and column
    block_m = pid * BLOCK_SIZE
    # Compute the block's starting column
    block_n = 0
    # Compute the block's starting row
    block_k = 0
    # Compute the block's row and column indices
    row = block_m + tl.arange(0, BLOCK_SIZE)
    col = block_n + tl.arange(0, BLOCK_SIZE)
    # Initialize accumulator to zero
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the k dimension
    for k in range(0, K, BLOCK_SIZE):
        # Load A and B
        a = tl.load(A + row[:, None] * stride_am + k * stride_ak, mask=row[:, None] * stride_am + k * stride_ak < M * stride_am + K * stride_ak, other=0.0)
        b = tl.load(B + k * stride_bk + col[None, :] * stride_bn, mask=k * stride_bk + col[None, :] * stride_bn < K * stride_bk + N * stride_bn, other=0.0)
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C + row[:, None] * stride_cm + col[None, :], acc, mask=row[:, None] * stride_cm + col[None, :] < M * stride_cm + N * stride_cn)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}
"""

# Load the CUDA C++ kernel
matmul_cuda = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A, B):
        # Ensure inputs are on the correct device and dtype
        A = A.to(device=A.device, dtype=torch.bfloat16)
        B = B.to(device=B.device, dtype=torch.bfloat16)
        
        # Determine the output shape
        M, K = A.shape
        N, _ = B.shape
        output_shape = (M, N)
        
        # Allocate output tensor
        C = torch.empty(output_shape, dtype=torch.bfloat16, device=A.device)
        
        # Launch the Triton kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), 128)
        
        # Launch the CUDA C++ kernel
        # matmul_cuda.launch(grid=(triton.cdiv(M, 128), triton.cdiv(N, 128)), block=(128, 128, 1), args=(A, B, C, M, N, K))
        
        return C