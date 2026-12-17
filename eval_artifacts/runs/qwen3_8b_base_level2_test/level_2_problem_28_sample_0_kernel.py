import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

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
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    pid_m = pid // (n // BLOCK_SIZE)
    pid_n = pid % (n // BLOCK_SIZE)

    # Compute the offset in the matrix
    m_offset = pid_m * BLOCK_SIZE
    n_offset = pid_n * BLOCK_SIZE

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the k dimension
    for k_idx in range(0, k, BLOCK_SIZE):
        # Load x and y
        x_block = tl.load(x + m_offset + k_idx * x_stride_n + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < k, other=0.0)
        y_block = tl.load(y + k_idx * y_stride_m + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < m, other=0.0)

        # Compute the dot product
        acc += tl.dot(x_block, y_block)

    # Store the result
    tl.store(out + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * out_stride_n + tl.arange(0, BLOCK_SIZE), acc)

# Triton kernel for instance normalization
@triton.jit
def instance_norm_kernel(
    x, mean, var, gamma, beta,
    out,
    x_stride_m, x_stride_n,
    mean_stride_m, mean_stride_n,
    var_stride_m, var_stride_n,
    gamma_stride_m, gamma_stride_n,
    beta_stride_m, beta_stride_n,
    out_stride_m, out_stride_n,
    batch_size, m, n,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 2D index
    pid = tl.program_id(axis=0)
    pid_m = pid // (n // BLOCK_SIZE)
    pid_n = pid % (n // BLOCK_SIZE)

    # Compute the offset in the matrix
    m_offset = pid_m * BLOCK_SIZE
    n_offset = pid_n * BLOCK_SIZE

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Load mean and var
    mean_block = tl.load(mean + m_offset + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < n, other=0.0)
    var_block = tl.load(var + m_offset + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < n, other=0.0)

    # Load x
    x_block = tl.load(x + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * x_stride_n + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < m, other=0.0)

    # Compute normalization
    x_norm = (x_block - mean_block) / tl.sqrt(var_block + 1e-5)

    # Apply gamma and beta
    x_norm = x_norm * gamma_block + beta_block

    # Store the result
    tl.store(out + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * out_stride_n + tl.arange(0, BLOCK_SIZE), x_norm)

# Triton kernel for element-wise addition and multiplication
@triton.jit
def add_mul_kernel(
    x, y, out,
    x_stride_m, x_stride_n,
    y_stride_m, y_stride_n,
    out_stride_m, out_stride_n,
    batch_size, m, n,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 2D index
    pid = tl.program_id(axis=0)
    pid_m = pid // (n // BLOCK_SIZE)
    pid_n = pid % (n // BLOCK_SIZE)

    # Compute the offset in the matrix
    m_offset = pid_m * BLOCK_SIZE
    n_offset = pid_n * BLOCK_SIZE

    # Load x and y
    x_block = tl.load(x + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * x_stride_n + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < m, other=0.0)
    y_block = tl.load(y + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * y_stride_n + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < m, other=0.0)

    # Compute addition and multiplication
    out_block = x_block + y_block
    out_block = out_block * y_block

    # Store the result
    tl.store(out + m_offset + n_offset + tl.arange(0, BLOCK_SIZE) * out_stride_n + tl.arange(0, BLOCK_SIZE), out_block)

# Custom CUDA C++ kernel for batch matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void bmm_kernel(
    const float* x, const float* y, float* out,
    int x_stride_m, int x_stride_n,
    int y_stride_m, int y_stride_n,
    int out_stride_m, int out_stride_n,
    int batch_size, int m, int n, int k)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int m_offset = (pid / (n / 128)) * 128;
    int n_offset = (pid % (n / 128)) * 128;

    float acc[128][128] = {0};

    for (int k_idx = 0; k_idx < k; k_idx += 128) {
        float x_block[128][128];
        float y_block[128][128];

        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 128; j++) {
                if (k_idx + j < k) {
                    x_block[i][j] = x[m_offset + i * x_stride_n + k_idx + j];
                    y_block[i][j] = y[k_idx + j * y_stride_m + m_offset + i];
                }
            }
        }

        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 128; j++) {
                for (int l = 0; l < 128; l++) {
                    acc[i][j] += x_block[i][l] * y_block[l][j];
                }
            }
        }
    }

    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            if (m_offset + i < m && n_offset + j < n) {
                out[m_offset + i * out_stride_n + n_offset + j] = acc[i][j];
            }
        }
    }
}
"""

# Custom CUDA C++ kernel for instance normalization
cpp_sources += """
__global__ void instance_norm_kernel(
    const float* x, const float* mean, const float* var, const float* gamma, const float* beta,
    float* out,
    int x_stride_m, int x_stride_n,
    int mean_stride_m, int mean_stride_n,
    int var_stride_m, int var_stride_n,
    int gamma_stride_m, int gamma_stride_n,
    int beta_stride_m, int beta_stride_n,
    int out_stride_m, int out_stride_n,
    int batch_size, int m, int n)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int m_offset = (pid / (n / 128)) * 128;
    int n_offset = (pid % (n / 128)) * 128;

    float acc[128][128] = {0};

    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            if (m_offset + i < m && n_offset + j < n) {
                float x_val = x[m_offset + i * x_stride_n + n_offset + j];
                float mean_val = mean[m_offset + j];
                float var_val = var[m_offset + j];
                float gamma_val = gamma[j];
                float beta_val = beta[j];

                float x_norm = (x_val - mean_val) / sqrtf(var_val + 1e-5);
                acc[i][j] = x_norm * gamma_val + beta_val;
            }
        }
    }

    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            if (m_offset + i < m && n_offset + j < n) {
                out[m_offset + i * out_stride_n + n_offset + j] = acc[i][j];
            }
        }
    }
}
"""

# Custom CUDA C++ kernel for element-wise addition and multiplication
cpp_sources += """
__global__ void add_mul_kernel(
    const float* x, const float* y, float* out,
    int x_stride_m, int x_stride_n,
    int y_stride_m, int y_stride_n,
    int out_stride_m, int out_stride_n,
    int batch_size, int m, int n)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int m_offset = (pid / (n / 128)) * 128;
    int n_offset = (pid % (n / 128)) * 128;

    float acc[128][128] = {0};

    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            if (m_offset + i < m && n_offset + j < n) {
                float x_val = x[m_offset + i * x_stride_n + n_offset + j];
                float y_val = y[m_offset + i * y_stride_n + n_offset + j];
                acc[i][j] = (x_val + y_val) * y_val;
            }
        }
    }

    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            if (m_offset + i < m && n_offset + j < n) {
                out[m_offset + i * out_stride_n + n_offset + j] = acc[i][j];
            }
        }
    }
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "bmm_kernel",
        "instance_norm_kernel",
        "add_mul_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.momentum = momentum

        # Initialize buffers for instance normalization
        self.register_buffer('gamma', torch.ones(out_features))
        self.register_buffer('beta', torch.zeros(out_features))
        self.register_buffer('running_mean', torch.zeros(out_features))
        self.register_buffer('running_var', torch.ones(out_features))

    def forward(self, x, y):
        # BMM: x (batch_size, in_features) -> (batch_size, out_features)
        batch_size = x.size(0)
        m = self.in_features
        n = self.out_features
        k = self.out_features

        # Allocate output
        out_bmm = torch.empty((batch_size, n), device=x.device, dtype=x.dtype)

        # Launch BMM kernel
        grid = (batch_size, 1)
        block = (128, 1)
        custom_ops.bmm_kernel[grid, block](
            x, y, out_bmm,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            out_bmm.stride(0), out_bmm.stride(1),
            batch_size, m, n, k
        )

        # Instance normalization
        x = out_bmm.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, out_features)
        x = x.to(torch.float32)

        # Compute mean and variance
        mean = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=False)

        # Update running mean and variance
        self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
        self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var

        # Normalize
        x = (x - mean[None, None, None, :]) / torch.sqrt(var[None, None, None, :] + self.eps)

        # Apply gamma and beta
        x = x * self.gamma[None, None, None, :] + self.beta[None, None, None, :]

        # Squeeze back
        x = x.squeeze(1).squeeze(2)

        # Convert back to original dtype
        x = x.to(x.dtype)

        # Add and multiply with y
        out_add_mul = torch.empty((batch_size, n), device=x.device, dtype=x.dtype)

        # Launch add_mul kernel
        grid = (batch_size, 1)
        block = (128, 1)
        custom_ops.add_mul_kernel[grid, block](
            x, y, out_add_mul,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            out_add_mul.stride(0), out_add_mul.stride(1),
            batch_size, n, n
        )

        return out_add_mul