import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for batched matrix multiplication
@triton.jit
def batched_mm_kernel(A, B, C, batch_idx, m, n, k, stride_Am, stride_Ak, stride_Bk, stride_Bn, stride_Cm, stride_Cn, BLOCK_SIZE: tl.constexpr):
    # Compute the position in the matrix
    pid = tl.program_id(0)
    pid_m = pid // n
    pid_n = pid % n

    # Allocate shared memory
    A_block = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    B_block = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    C_block = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the batch
    for batch in range(batch_idx):
        # Load A and B blocks
        for i in range(BLOCK_SIZE):
            a = tl.load(A + batch * stride_Am + i * stride_Ak + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < k)
            A_block[i] = a
        for i in range(BLOCK_SIZE):
            b = tl.load(B + batch * stride_Bk + i * stride_Bn + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < n)
            B_block[i] = b

        # Compute C_block = A_block * B_block
        for i in range(BLOCK_SIZE):
            for j in range(BLOCK_SIZE):
                for k in range(BLOCK_SIZE):
                    C_block[i, j] += A_block[i, k] * B_block[k, j]

        # Store C_block
        for i in range(BLOCK_SIZE):
            tl.store(C + batch * stride_Cm + pid_m * stride_Cn + i * stride_Cn + tl.arange(0, BLOCK_SIZE), C_block[i], mask=tl.arange(0, BLOCK_SIZE) < n)

# Triton kernel launcher
def batched_mm(A, B, C, batch_idx, m, n, k, stride_Am, stride_Ak, stride_Bk, stride_Bn, stride_Cm, stride_Cn):
    grid = (batch_idx,)
    batched_mm_kernel[grid, (BLOCK_SIZE,)](A, B, C, batch_idx, m, n, k, stride_Am, stride_Ak, stride_Bk, stride_Bn, stride_Cm, stride_Cn, BLOCK_SIZE)

# Custom CUDA C++ kernel for batched matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void batched_mm_kernel(float* A, float* B, float* C, int batch_idx, int m, int n, int k, int stride_Am, int stride_Ak, int stride_Bk, int stride_Bn, int stride_Cm, int stride_Cn) {
    int batch = blockIdx.x;
    int row = threadIdx.x;
    int col = threadIdx.y;
    int block_size = blockDim.x;

    __shared__ float A_block[block_size][block_size];
    __shared__ float B_block[block_size][block_size];
    __shared__ float C_block[block_size][block_size];

    for (int i = 0; i < block_size; i++) {
        A_block[i][row] = A[batch * stride_Am + row * stride_Ak + i * stride_Ak + i];
        B_block[i][col] = B[batch * stride_Bk + col * stride_Bn + i * stride_Bn + i];
    }
    __syncthreads();

    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            for (int l = 0; l < block_size; l++) {
                C_block[i][j] += A_block[i][l] * B_block[l][j];
            }
        }
    }
    __syncthreads();

    for (int i = 0; i < block_size; i++) {
        C[batch * stride_Cm + row * stride_Cn + i * stride_Cn + col] = C_block[i][col];
    }
}
"""

# Load the CUDA C++ kernel
model_new_cuda = load_inline(
    name="model_new_cuda",
    cpp_sources=cpp_sources,
    functions=["batched_mm_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        batch_size = A.size(0)
        m = A.size(1)
        k = A.size(2)
        n = B.size(2)
        
        # Ensure the output tensor is allocated
        C = torch.empty((batch_size, m, n), dtype=A.dtype, device=A.device)
        
        # Triton kernel launch
        # batched_mm(A, B, C, batch_size, m, n, k, A.stride(1), A.stride(2), B.stride(1), B.stride(2), C.stride(1), C.stride(2))
        
        # CUDA C++ kernel launch
        model_new_cuda.batched_mm_kernel(
            A, B, C, 
            torch.tensor(batch_size, device=A.device), 
            m, n, k, 
            A.stride(1), A.stride(2), 
            B.stride(1), B.stride(2), 
            C.stride(1), C.stride(2)
        )
        
        return C