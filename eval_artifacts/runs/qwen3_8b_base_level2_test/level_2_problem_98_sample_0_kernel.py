import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ab, stride_cm, stride_cn, scale_factor, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_k = (K + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute the block of the output matrix
    block_m = pid // num_block_n
    block_n = pid % num_block_n

    # Compute the offset of the block in the output matrix
    off_cm = block_m * BLOCK_SIZE * stride_cm + block_n * BLOCK_SIZE
    off_cm = off_cm + tl.arange(0, BLOCK_SIZE) * stride_cm

    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the k dimension
    for k in range(num_block_k):
        # Compute the offset of the block in the A and B matrices
        off_am = block_m * BLOCK_SIZE * stride_am + k * BLOCK_SIZE
        off_am = off_am + tl.arange(0, BLOCK_SIZE) * stride_am
        off_ab = k * BLOCK_SIZE * stride_ab + block_n * BLOCK_SIZE
        off_ab = off_ab + tl.arange(0, BLOCK_SIZE) * stride_ab

        # Load the A and B blocks
        a = tl.load(A + off_am, mask=tl.arange(0, BLOCK_SIZE) < K, other=0.0)
        b = tl.load(B + off_ab, mask=tl.arange(0, BLOCK_SIZE) < K, other=0.0)

        # Compute the dot product
        acc += tl.dot(a, b)

    # Apply the scale factor
    acc = acc * scale_factor

    # Store the result
    tl.store(C + off_cm, acc)

# Triton kernel for average pooling
@triton.jit
def avg_pool_kernel(x, y, M, N, K, stride_x, stride_y, pool_kernel_size, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute the block of the output matrix
    block_m = pid // num_block_n
    block_n = pid % num_block_n

    # Compute the offset of the block in the input and output matrices
    off_x = block_m * BLOCK_SIZE * stride_x + block_n * BLOCK_SIZE
    off_x = off_x + tl.arange(0, BLOCK_SIZE) * stride_x
    off_y = block_m * BLOCK_SIZE * stride_y + block_n * BLOCK_SIZE
    off_y = off_y + tl.arange(0, BLOCK_SIZE) * stride_y

    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    count = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the k dimension
    for k in range(pool_kernel_size):
        # Compute the offset of the block in the input matrix
        off_x_k = off_x + k * stride_x
        a = tl.load(x + off_x_k, mask=tl.arange(0, BLOCK_SIZE) < K, other=0.0)
        acc += a
        count += 1

    # Compute the average
    acc = acc / count

    # Store the result
    tl.store(y + off_y, acc)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(x, y, M, N, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute the block of the output matrix
    block_m = pid // num_block_n
    block_n = pid % num_block_n

    # Compute the offset of the block in the input and output matrices
    off_x = block_m * BLOCK_SIZE * stride_x + block_n * BLOCK_SIZE
    off_x = off_x + tl.arange(0, BLOCK_SIZE)
    off_y = block_m * BLOCK_SIZE * stride_y + block_n * BLOCK_SIZE
    off_y = off_y + tl.arange(0, BLOCK_SIZE)

    # Load the input
    x_val = tl.load(x + off_x, mask=tl.arange(0, BLOCK_SIZE) < N, other=0.0)

    # Compute GELU
    y_val = 0.5 * x_val * (1.0 + tl.erf(x_val / (2.0 * tl.sqrt(1.0))))
    tl.store(y + off_y, y_val)

# Triton kernel for max operation
@triton.jit
def max_kernel(x, y, M, N, BLOCK_SIZE):
    # Each thread computes a single element of the output
    pid = tl.program_id(0)
    num_block_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute the block of the output matrix
    block_m = pid // num_block_n
    block_n = pid % num_block_n

    # Compute the offset of the block in the input and output matrices
    off_x = block_m * BLOCK_SIZE * stride_x + block_n * BLOCK_SIZE
    off_x = off_x + tl.arange(0, BLOCK_SIZE)
    off_y = block_m * BLOCK_SIZE * stride_y + block_n * BLOCK_SIZE
    off_y = off_y + tl.arange(0, BLOCK_SIZE)

    # Load the input
    x_val = tl.load(x + off_x, mask=tl.arange(0, BLOCK_SIZE) < N, other=-float('inf'))

    # Compute max
    y_val = tl.max(x_val)
    tl.store(y + off_y, y_val)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K, int stride_am, int stride_ab, int stride_cm, int stride_cn, float scale_factor) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = blockDim.x * gridDim.x;
    int num_blocks = (M * N + num_threads - 1) / num_threads;

    for (int i = tid; i < M * N; i += num_threads) {
        int m = i / N;
        int n = i % N;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += A[m * stride_am + k * stride_am + n] * B[k * stride_ab + n * stride_ab + m];
        }
        C[m * stride_cm + n] = acc * scale_factor;
    }
}
"""

# Load the CUDA C++ kernel
matmul_kernel_cuda = load_inline(
    name="matmul_kernel",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=False
)

# Load the CUDA C++ kernel for average pooling
cpp_sources_avg_pool = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>

__global__ void avg_pool_kernel(float* x, float* y, int M, int N, int K, int stride_x, int stride_y, int pool_kernel_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = blockDim.x * gridDim.x;
    int num_blocks = (M * N + num_threads - 1) / num_threads;

    for (int i = tid; i < M * N; i += num_threads) {
        int m = i / N;
        int n = i % N;
        float acc = 0.0f;
        int count = 0;
        for (int k = 0; k < pool_kernel_size; k++) {
            acc += x[m * stride_x + k * stride_x + n];
            count++;
        }
        y[m * stride_y + n] = acc / count;
    }
}
"""

# Load the CUDA C++ kernel for average pooling
avg_pool_kernel_cuda = load_inline(
    name="avg_pool_kernel",
    cpp_sources=cpp_sources_avg_pool,
    functions=["avg_pool_kernel"],
    verbose=False
)

# Load the CUDA C++ kernel for GELU activation
cpp_sources_gelu = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>

__global__ void gelu_kernel(float* x, float* y, int M, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = blockDim.x * gridDim.x;
    int num_blocks = (M * N + num_threads - 1) / num_threads;

    for (int i = tid; i < M * N; i += num_threads) {
        int m = i / N;
        int n = i % N;
        float x_val = x[m * N + n];
        float y_val = 0.5 * x_val * (1.0 + erf(x_val / (2.0 * sqrt(1.0))));
        y[m * N + n] = y_val;
    }
}
"""

# Load the CUDA C++ kernel for GELU activation
gelu_kernel_cuda = load_inline(
    name="gelu_kernel",
    cpp_sources=cpp_sources_gelu,
    functions=["gelu_kernel"],
    verbose=False
)

# Load the CUDA C++ kernel for max operation
cpp_sources_max = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>

__global__ void max_kernel(float* x, float* y, int M, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = blockDim.x * gridDim.x;
    int num_blocks = (M * N + num_threads - 1) / num_threads;

    for (int i = tid; i < M * N; i += num_threads) {
        int m = i / N;
        int n = i % N;
        float x_val = x[m * N + n];
        float y_val = x_val;
        for (int k = 0; k < N; k++) {
            if (x[m * N + k] > y_val) {
                y_val = x[m * N + k];
            }
        }
        y[m] = y_val;
    }
}
"""

# Load the CUDA C++ kernel for max operation
max_kernel_cuda = load_inline(
    name="max_kernel",
    cpp_sources=cpp_sources_max,
    functions=["max_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.pool_kernel_size = pool_kernel_size
        self.scale_factor = scale_factor

    def forward(self, x):
        # Matrix multiplication
        M = x.shape[0]
        N = x.shape[1]
        K = self.in_features
        C = torch.empty(M, self.out_features, device=x.device, dtype=x.dtype)
        matmul_kernel_cuda(
            grid=(triton.cdiv(M * self.out_features, 128),),
            block=(128,),
            args=(x.data_ptr(), C.data_ptr(), M, N, K, x.stride(0), x.stride(1), C.stride(0), C.stride(1), self.scale_factor)
        )

        # Average pooling
        M = C.shape[0]
        N = C.shape[1]
        K = self.out_features
        y = torch.empty(M, N, device=C.device, dtype=C.dtype)
        avg_pool_kernel_cuda(
            grid=(triton.cdiv(M * N, 128),),
            block=(128,),
            args=(C.data_ptr(), y.data_ptr(), M, N, K, C.stride(0), y.stride(0), self.pool_kernel_size)
        )

        # GELU activation
        M = y.shape[0]
        N = y.shape[1]
        gelu_kernel_cuda(
            grid=(triton.cdiv(M * N, 128),),
            block=(128,),
            args=(y.data_ptr(), y.data_ptr(), M, N)
        )

        # Max operation
        M = y.shape[0]
        N = y.shape[1]
        z = torch.empty(M, device=y.device, dtype=y.dtype)
        max_kernel_cuda(
            grid=(triton.cdiv(M, 128),),
            block=(128,),
            args=(y.data_ptr(), z.data_ptr(), M, N)
        )

        return z