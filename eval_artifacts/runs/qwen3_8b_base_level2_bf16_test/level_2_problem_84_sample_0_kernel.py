import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + (row * strideA)
    B = B + (col * strideB)
    # Compute the dot product
    C = C + (row * strideC)
    C = tl.load(C + col, mask=col < N, other=0.0)
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * strideA + col, mask=col < K, other=0.0)
        b = tl.load(B + k * strideB + row, mask=row < K, other=0.0)
        C += tl.dot(a, b)
    # Scale and store
    C = C * scale
    tl.store(C + col, C, mask=col < N)

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(x, mean, var, gamma, beta, y, M, N, strideX, strideY, eps):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row * strideX)
    # Compute mean and var
    mean = mean + (col * strideX)
    var = var + (col * strideX)
    # Compute y
    y = y + (row * strideY)
    # Compute normalization
    x = x + col
    x = tl.load(x, mask=col < N, other=0.0)
    x = (x - mean[col]) / tl.sqrt(var[col] + eps)
    x = x * gamma[col] + beta[col]
    tl.store(y + col, x, mask=col < N)

# Triton kernel for softmax
@triton.jit
def softmax_kernel(x, y, M, N, strideX, strideY):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row * strideX)
    # Compute max and exp
    max_val = tl.max(x + col, axis=0)
    exp = tl.exp(x + col - max_val)
    # Compute sum
    sum_exp = tl.sum(exp, axis=0)
    # Compute softmax
    y = y + (row * strideY)
    y = tl.load(y + col, mask=col < N, other=0.0)
    y = exp[col] / sum_exp
    tl.store(y + col, y, mask=col < N)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = threadIdx.y;
    __shared__ float sharedA[128];
    __shared__ float sharedB[128];
    float acc = 0.0f;
    for (int k = 0; k < K; k += 128) {
        sharedA[threadIdx.y] = A[row * strideA + k * strideA + col];
        sharedB[threadIdx.x] = B[k * strideB + row * strideB + threadIdx.x];
        __syncthreads();
        for (int i = 0; i < 128; ++i) {
            acc += sharedA[i] * sharedB[i];
        }
        __syncthreads();
    }
    C[row * strideC + col] = acc * scale;
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batch_norm_kernel(float* x, float* mean, float* var, float* gamma, float* beta, float* y, int M, int N, int strideX, int strideY, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = threadIdx.y;
    __shared__ float sharedX[128];
    __shared__ float sharedMean[128];
    __shared__ float sharedVar[128];
    __shared__ float sharedGamma[128];
    __shared__ float sharedBeta[128];
    float acc = 0.0f;
    for (int i = 0; i < N; ++i) {
        sharedX[i] = x[row * strideX + i];
        sharedMean[i] = mean[i];
        sharedVar[i] = var[i];
        sharedGamma[i] = gamma[i];
        sharedBeta[i] = beta[i];
    }
    __syncthreads();
    float x_val = sharedX[col];
    float mean_val = sharedMean[col];
    float var_val = sharedVar[col];
    float gamma_val = sharedGamma[col];
    float beta_val = sharedBeta[col];
    float norm = (x_val - mean_val) / sqrt(var_val + eps);
    y[row * strideY + col] = norm * gamma_val + beta_val;
}
"""

# Custom CUDA C++ kernel for softmax
cpp_sources += """
__global__ void softmax_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = threadIdx.y;
    __shared__ float sharedX[128];
    __shared__ float sharedY[128];
    float max_val = -1e30f;
    float sum_exp = 0.0f;
    for (int i = 0; i < N; ++i) {
        sharedX[i] = x[row * strideX + i];
        sharedY[i] = 0.0f;
    }
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        max_val = fmaxf(max_val, sharedX[i]);
    }
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        sharedY[i] = expf(sharedX[i] - max_val);
        sum_exp += sharedY[i];
    }
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        sharedY[i] /= sum_exp;
    }
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        y[row * strideY + i] = sharedY[i];
    }
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "batch_norm_kernel", "softmax_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum
        self.scale = nn.Parameter(torch.ones(scale_shape, dtype=torch.float32))
        self.register_buffer("running_mean", torch.zeros(out_features, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(out_features, dtype=torch.float32))

    def forward(self, x):
        # GEMM
        M, K = x.shape
        N = self.out_features
        A = x.contiguous()
        B = torch.randn(K, N, dtype=torch.float32, device=x.device)
        C = torch.zeros(M, N, dtype=torch.float32, device=x.device)
        grid = (M + 127) // 128
        custom_ops.gemm_kernel(
            A, B, C, M, N, K, A.stride(0), B.stride(0), C.stride(0), self.scale.item()
        )
        # Batch Normalization
        x = C
        mean = torch.mean(x, dim=0)
        var = torch.var(x, dim=0)
        self.running_mean = self.bn_momentum * mean + (1 - self.bn_momentum) * self.running_mean
        self.running_var = self.bn_momentum * var + (1 - self.bn_momentum) * self.running_var
        x = (x - self.running_mean) / torch.sqrt(self.running_var + self.bn_eps)
        x = x * self.scale + torch.zeros_like(self.scale)
        # Softmax
        x = x.contiguous()
        y = torch.zeros_like(x)
        grid = (M + 127) // 128
        custom_ops.softmax_kernel(x, y, M, N, x.stride(0), y.stride(0))
        return y