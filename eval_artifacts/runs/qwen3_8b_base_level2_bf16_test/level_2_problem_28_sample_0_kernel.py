import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for batch matrix multiplication (BMM)
@triton.jit
def bmm_kernel(
    x, y, out,
    x_stride_m, x_stride_n,
    y_stride_m, y_stride_n,
    out_stride_m, out_stride_n,
    batch_size, m, n, k,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    block_m = pid // (n // BLOCK_SIZE)
    block_n = pid % (n // BLOCK_SIZE)
    # Compute the block offset
    block_m_start = block_m * BLOCK_SIZE
    block_n_start = block_n * BLOCK_SIZE
    # Compute the block range
    block_m_end = block_m_start + BLOCK_SIZE
    block_n_end = block_n_start + BLOCK_SIZE
    # Compute the block index in the matrix
    m_offsets = tl.arange(0, BLOCK_SIZE)
    n_offsets = tl.arange(0, BLOCK_SIZE)
    # Compute the block index in the matrix
    m_offsets += block_m_start
    n_offsets += block_n_start
    # Load x
    x_ptrs = x + m_offsets[:, None] * x_stride_n + n_offsets[None, :] * x_stride_m
    x = tl.load(x_ptrs, mask=m_offsets < m, mask=n_offsets < k, other=0.0)
    # Load y
    y_ptrs = y + m_offsets[:, None] * y_stride_n + n_offsets[None, :] * y_stride_m
    y = tl.load(y_ptrs, mask=m_offsets < k, mask=n_offsets < n, other=0.0)
    # Compute the product
    out_ptrs = out + m_offsets[:, None] * out_stride_n + n_offsets[None, :] * out_stride_m
    out = tl.dot(x, y)
    # Store the result
    tl.store(out_ptrs, out, mask=m_offsets < m, mask=n_offsets < n)

# Triton kernel for instance normalization
@triton.jit
def instance_norm_kernel(
    x, mean, var, gamma, beta,
    x_stride_m, x_stride_n,
    mean_stride_m, mean_stride_n,
    var_stride_m, var_stride_n,
    gamma_stride_m, gamma_stride_n,
    beta_stride_m, beta_stride_n,
    out,
    out_stride_m, out_stride_n,
    batch_size, m, n,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    block_m = pid // (n // BLOCK_SIZE)
    block_n = pid % (n // BLOCK_SIZE)
    # Compute the block offset
    block_m_start = block_m * BLOCK_SIZE
    block_n_start = block_n * BLOCK_SIZE
    # Compute the block range
    block_m_end = block_m_start + BLOCK_SIZE
    block_n_end = block_n_start + BLOCK_SIZE
    # Compute the block index in the matrix
    m_offsets = tl.arange(0, BLOCK_SIZE)
    n_offsets = tl.arange(0, BLOCK_SIZE)
    # Compute the block index in the matrix
    m_offsets += block_m_start
    n_offsets += block_n_start
    # Load x
    x_ptrs = x + m_offsets[:, None] * x_stride_n + n_offsets[None, :] * x_stride_m
    x = tl.load(x_ptrs, mask=m_offsets < m, mask=n_offsets < n, other=0.0)
    # Load mean and var
    mean_ptrs = mean + m_offsets[:, None] * mean_stride_n + n_offsets[None, :] * mean_stride_m
    mean = tl.load(mean_ptrs, mask=m_offsets < m, mask=n_offsets < n, other=0.0)
    var_ptrs = var + m_offsets[:, None] * var_stride_n + n_offsets[None, :] * var_stride_m
    var = tl.load(var_ptrs, mask=m_offsets < m, mask=n_offsets < n, other=0.0)
    # Load gamma and beta
    gamma_ptrs = gamma + m_offsets[:, None] * gamma_stride_n + n_offsets[None, :] * gamma_stride_m
    gamma = tl.load(gamma_ptrs, mask=m_offsets < m, mask=n_offsets < n, other=0.0)
    beta_ptrs = beta + m_offsets[:, None] * beta_stride_n + n_offsets[None, :] * beta_stride_m
    beta = tl.load(beta_ptrs, mask=m_offsets < m, mask=n_offsets < n, other=0.0)
    # Compute normalization
    x = (x - mean) * tl.rsqrt(var + 1e-5)
    # Apply gamma and beta
    x = x * gamma + beta
    # Store the result
    out_ptrs = out + m_offsets[:, None] * out_stride_n + n_offsets[None, :] * out_stride_m
    tl.store(out_ptrs, x, mask=m_offsets < m, mask=n_offsets < n)

# Custom CUDA C++ kernel for batch matrix multiplication (BMM)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void bmm_kernel(
    const half* x, const half* y, half* out,
    int x_stride_m, int x_stride_n,
    int y_stride_m, int y_stride_n,
    int out_stride_m, int out_stride_n,
    int batch_size, int m, int n, int k
) {
    int batch = blockIdx.x;
    int row = threadIdx.x;
    int col = threadIdx.y;
    int block_size = 16;
    int row_start = row * block_size;
    int col_start = col * block_size;
    __shared__ half s_data[16][16];
    half val = 0.0f;
    for (int i = 0; i < k; i += block_size) {
        int x_row = row_start + i;
        int y_col = col_start + i;
        int x_col = i + row;
        int y_row = i + col;
        half x_val = x[batch * x_stride_m * k + x_row * x_stride_n + x_col];
        half y_val = y[batch * y_stride_m * k + y_row * y_stride_n + y_col];
        val += x_val * y_val;
    }
    out[batch * out_stride_m * n + row * out_stride_n + col] = val;
}
"""

# Custom CUDA C++ kernel for instance normalization
cpp_sources += """
__global__ void instance_norm_kernel(
    const half* x, const half* mean, const half* var, const half* gamma, const half* beta,
    int x_stride_m, int x_stride_n,
    int mean_stride_m, int mean_stride_n,
    int var_stride_m, int var_stride_n,
    int gamma_stride_m, int gamma_stride_n,
    int beta_stride_m, int beta_stride_n,
    half* out,
    int out_stride_m, int out_stride_n,
    int batch_size, int m, int n
) {
    int batch = blockIdx.x;
    int row = threadIdx.x;
    int col = threadIdx.y;
    int block_size = 16;
    int row_start = row * block_size;
    int col_start = col * block_size;
    __shared__ half s_data[16][16];
    half val = 0.0f;
    for (int i = 0; i < m; i += block_size) {
        int x_row = row_start + i;
        int x_col = i + row;
        int mean_row = i + row;
        int mean_col = col;
        int var_row = i + row;
        int var_col = col;
        int gamma_row = i + row;
        int gamma_col = col;
        int beta_row = i + row;
        int beta_col = col;
        half x_val = x[batch * x_stride_m * n + x_row * x_stride_n + x_col];
        half mean_val = mean[batch * mean_stride_m * n + mean_row * mean_stride_n + mean_col];
        half var_val = var[batch * var_stride_m * n + var_row * var_stride_n + var_col];
        half gamma_val = gamma[batch * gamma_stride_m * n + gamma_row * gamma_stride_n + gamma_col];
        half beta_val = beta[batch * beta_stride_m * n + beta_row * beta_stride_n + beta_col];
        val = (x_val - mean_val) * __h2f(gamma_val) / __h2f(sqrtf(var_val + 1e-5)) + beta_val;
    }
    out[batch * out_stride_m * n + row * out_stride_n + col] = val;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["bmm_kernel", "instance_norm_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.momentum = momentum
        self.register_buffer('gamma', torch.ones(out_features, dtype=torch.bfloat16))
        self.register_buffer('beta', torch.zeros(out_features, dtype=torch.bfloat16))
        self.register_buffer('running_mean', torch.zeros(out_features, dtype=torch.bfloat16))
        self.register_buffer('running_var', torch.ones(out_features, dtype=torch.bfloat16))

    def forward(self, x, y):
        # BMM: x (batch_size, in_features) @ y (batch_size, out_features) -> (batch_size, out_features)
        batch_size = x.shape[0]
        m = x.shape[1]
        n = y.shape[1]
        k = self.out_features
        x = x.to(torch.bfloat16)
        y = y.to(torch.bfloat16)
        out = torch.empty((batch_size, n), dtype=torch.bfloat16, device=x.device)
        # Launch BMM kernel
        grid = (batch_size,)
        bmm_kernel[grid](x, y, out,
                         x.stride(0), x.stride(1),
                         y.stride(0), y.stride(1),
                         out.stride(0), out.stride(1),
                         batch_size, m, n, k)
        # Instance normalization
        # Compute mean and var
        mean = torch.mean(out, dim=1, keepdim=True)
        var = torch.var(out, dim=1, keepdim=True, unbiased=False)
        # Update running mean and var
        self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
        self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        # Normalize
        out = (out - mean) * torch.rsqrt(var + self.eps)
        # Apply gamma and beta
        out = out * self.gamma + self.beta
        # Residual addition and multiplication
        out = out + y
        out = out * y
        return out