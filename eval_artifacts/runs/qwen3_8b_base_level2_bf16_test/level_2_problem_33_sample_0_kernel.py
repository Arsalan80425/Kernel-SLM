import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (general matrix multiplication)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, scale, dtype):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load A and B
    A = A + row * strideA
    B = B + col * strideB
    # Initialize C
    C = C + row * strideC + col * strideC
    C = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Compute the GEMM
    for k in range(0, K, BLOCK):
        a = tl.load(A + k * strideA, mask=row < M, other=0.0)
        b = tl.load(B + k * strideB, mask=col < N, other=0.0)
        C += tl.dot(a, b)
    # Apply scale and cast to output dtype
    C = C * scale
    tl.store(C, C)

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(x, mean, var, gamma, beta, out, M, N, eps, dtype):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the row and column indices
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    # Load x
    x = x + row * strideX + col * strideX
    # Compute mean and var
    mean = mean + row * strideMean
    var = var + row * strideVar
    gamma = gamma + row * strideGamma
    beta = beta + row * strideBeta
    out = out + row * strideOut + col * strideOut
    # Compute normalization
    x = x - mean
    x = x * tl.rsqrt(var + eps)
    x = x * gamma + beta
    # Store result
    tl.store(out, x)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale_shape = scale_shape
        self.eps = eps
        self.momentum = momentum
        # Initialize parameters
        self.scale = nn.Parameter(torch.randn(scale_shape, dtype=torch.bfloat16))
        # Register buffers for batch normalization
        self.register_buffer('running_mean', torch.zeros(out_features, dtype=torch.bfloat16))
        self.register_buffer('running_var', torch.ones(out_features, dtype=torch.bfloat16))
        # Initialize moving average
        self.running_mean = torch.zeros(out_features, dtype=torch.bfloat16)
        self.running_var = torch.ones(out_features, dtype=torch.bfloat16)

    def forward(self, x):
        # GEMM (general matrix multiplication)
        # x: (batch_size, in_features)
        # Output: (batch_size, out_features)
        batch_size = x.shape[0]
        # Compute GEMM
        # Use Triton kernel for GEMM
        # Prepare inputs
        A = x.contiguous()
        B = torch.randn(self.in_features, self.out_features, dtype=torch.bfloat16)
        C = torch.zeros(batch_size, self.out_features, dtype=torch.bfloat16)
        # Launch GEMM kernel
        grid = (triton.cdiv(self.out_features, 128),)
        gemm_kernel[grid](A, B, C, batch_size, self.out_features, self.in_features,
                          A.stride(0), B.stride(0), C.stride(0),
                          self.scale, torch.bfloat16)
        # Apply scaling
        # x = x * self.scale
        # Use Triton kernel for scaling
        # Prepare inputs
        x = C
        scale = self.scale
        out = torch.zeros_like(x)
        # Launch scaling kernel
        grid = (triton.cdiv(self.out_features, 128),)
        scale_kernel[grid](x, scale, out, batch_size, self.out_features, torch.bfloat16)
        # Batch normalization
        # Compute mean and var
        # Use Triton kernel for batch normalization
        # Prepare inputs
        x = out
        mean = self.running_mean
        var = self.running_var
        gamma = self.scale
        beta = torch.zeros(self.out_features, dtype=torch.bfloat16)
        out = torch.zeros_like(x)
        # Launch batch normalization kernel
        grid = (triton.cdiv(self.out_features, 128),)
        batch_norm_kernel[grid](x, mean, var, gamma, beta, out, batch_size, self.out_features,
                               self.eps, torch.bfloat16)
        return out