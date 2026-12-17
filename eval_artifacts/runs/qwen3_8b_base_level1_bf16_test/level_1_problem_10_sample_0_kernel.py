import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D tensor-matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, N, M, K, L, stride_A, stride_B, stride_C, BLOCK_SIZE):
    # Each thread handles a single element of C
    pid = tl.program_id(0)
    # Compute the position in C
    c = pid
    # Compute the row and column indices in C
    m = c // L
    l = c % L
    # Compute the row indices in A and B
    k = tl.arange(0, K)
    # Load A[m, k] and B[k, l]
    a = tl.load(A + m * stride_A + k * 1)
    b = tl.load(B + k * stride_B + l * 1)
    # Compute the dot product
    c_val = tl.dot(a, b)
    # Store the result
    tl.store(C + c, c_val)

# Custom CUDA C++ kernel for 3D tensor-matrix multiplication
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(
    const half* A,
    const half* B,
    half* C,
    int N,
    int M,
    int K,
    int L,
    int stride_A,
    int stride_B,
    int stride_C,
    int block_size
) {
    int m = blockIdx.x;
    int l = threadIdx.x;
    int k = threadIdx.y;
    int n = threadIdx.z;

    __shared__ half shared_A[K];
    __shared__ half shared_B[K];

    half a = 0;
    half b = 0;
    half c = 0;

    for (int i = 0; i < K; i += block_size) {
        // Load A[m, i + n]
        a = A[m * stride_A + i + n];
        // Load B[i + n, l]
        b = B[i + n * stride_B + l];
        // Accumulate
        c += a * b;
    }

    // Store result
    C[m * stride_C + l] = c;
}
"""

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.kernel = load_inline(
            name="matmul_kernel",
            cpp_sources=cpp_sources,
            cuda_sources=[],
            functions=["matmul_kernel"],
            verbose=False
        )

    def forward(self, A, B):
        # Ensure inputs are in BF16
        A = A.to(torch.bfloat16)
        B = B.to(torch.bfloat16)
        # Compute output shape
        N, M, K = A.shape
        _, L = B.shape
        # Output shape is (N, M, L)
        output = torch.empty((N, M, L), dtype=torch.bfloat16, device=A.device)
        # Launch kernel
        grid_size = (N,)
        block_size = (K,)
        self.kernel(
            A,
            B,
            output,
            torch.tensor(N),
            torch.tensor(M),
            torch.tensor(K),
            torch.tensor(L),
            torch.tensor(A.stride(0)),
            torch.tensor(A.stride(1)),
            torch.tensor(output.stride(0)),
            torch.tensor(block_size),
            grid=grid_size,
            block=block_size
        )
        return output