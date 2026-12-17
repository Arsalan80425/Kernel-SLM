import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale, dtype):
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
    # Initialize C
    C = C + (row * strideC) + (col * strideC)
    C = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Compute the dot product
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * strideA, mask=row < M, other=0.0)
        b = tl.load(B + k * strideB, mask=col < N, other=0.0)
        C += tl.dot(a, b)
    # Store the result
    tl.store(C, C, mask=row < M, mask=col < N)

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(x, mean, var, gamma, beta, out, M, N, eps, dtype):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + (row * strideX) + (col * strideX)
    # Compute mean and var
    mean = mean + (row * strideMean)
    var = var + (row * strideVar)
    gamma = gamma + (row * strideGamma)
    beta = beta + (row * strideBeta)
    out = out + (row * strideOut) + (col * strideOut)
    # Compute normalization
    x = (x - mean[row]) / tl.sqrt(var[row] + eps)
    # Apply gamma and beta
    out = x * gamma[row] + beta[row]
    # Store the result
    tl.store(out, out, mask=row < M, mask=col < N)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale_shape = scale_shape
        self.eps = eps
        self.momentum = momentum

        # Custom GEMM kernel
        self.gemm_kernel = gemm_kernel
        self.batch_norm_kernel = batch_norm_kernel

        # Parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16))
        self.scale = nn.Parameter(torch.randn(*scale_shape, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
        self.running_mean = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        self.running_var = nn.Parameter(torch.ones(out_features, dtype=torch.bfloat16))

    def forward(self, x):
        # GEMM: x @ self.weight
        # Convert to float32 for accumulation
        x = x.to(torch.float32)
        weight = self.weight.to(torch.float32)
        out = torch.empty_like(x, dtype=torch.float32)
        # Launch GEMM kernel
        grid = (x.shape[0],)
        self.gemm_kernel[grid](x, weight, out, x.shape[0], self.out_features, self.in_features,
                               x.stride(0), weight.stride(0), out.stride(0), self.scale, torch.float32)
        # Scale
        out = out * self.scale.to(out.dtype)
        # Batch normalization
        # Compute mean and var
        mean = torch.mean(out, dim=0)
        var = torch.var(out, dim=0)
        # Update running mean and var
        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        # Normalize
        out = (out - self.running_mean) / torch.sqrt(self.running_var + self.eps)
        # Apply gamma and beta
        out = out * self.scale + self.bias
        # Convert back to bfloat16
        return out.to(torch.bfloat16)