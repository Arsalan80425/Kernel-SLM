import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block size
    block_m = min(BLOCK_SIZE, M - m)
    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    # Iterate over the columns of B
    for k in range(0, K, BLOCK_SIZE):
        # Load the A matrix block
        a = tl.load(a_ptr + m + k * stride_ak, (block_m, BLOCK_SIZE), boundary_check=(0, 1))
        # Load the B matrix block
        b = tl.load(b_ptr + k * stride_bk + n * stride_bn, (BLOCK_SIZE, BLOCK_SIZE), boundary_check=(0, 1))
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(c_ptr + m + n * stride_cn, acc, (block_m, BLOCK_SIZE))

# Triton kernel for batch normalization
@triton.jit
def batch_norm_kernel(
    x_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr,
    output_ptr,
    N, C, H, W,
    eps,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    # Load the input values
    x = tl.load(x_ptr + n + offset, (block_n, C * H * W), boundary_check=(0, 1))
    # Compute the mean and variance
    mean = tl.sum(x, axis=1) / (C * H * W)
    var = tl.sum((x - mean[:, None, None, None]) ** 2, axis=1) / (C * H * W)
    # Compute the output
    output = gamma_ptr[0] * (x - mean[:, None, None, None]) / tl.sqrt(var[:, None, None, None] + eps) + beta_ptr[0]
    # Store the output
    tl.store(output_ptr + n + offset, output, (block_n, C * H * W))

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    x_ptr, bias_ptr, output_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    # Load the input values
    x = tl.load(x_ptr + n + offset, (block_n, C * H * W), boundary_check=(0, 1))
    # Load the bias value
    bias = tl.load(bias_ptr)
    # Add the bias
    output = x + bias
    # Store the output
    tl.store(output_ptr + n + offset, output, (block_n, C * H * W))

# Triton kernel for division
@triton.jit
def div_kernel(
    x_ptr, output_ptr,
    N, C, H, W,
    divide_value,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    # Load the input values
    x = tl.load(x_ptr + n + offset, (block_n, C * H * W), boundary_check=(0, 1))
    # Divide by the value
    output = x / divide_value
    # Store the output
    tl.store(output_ptr + n + offset, output, (block_n, C * H * W))

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(
    x_ptr, output_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block size
    block_n = min(BLOCK_SIZE, N - n)
    # Compute the offset for the current block
    offset = tl.arange(0, BLOCK_SIZE)
    # Load the input values
    x = tl.load(x_ptr + n + offset, (block_n, C * H * W), boundary_check=(0, 1))
    # Compute the Swish activation
    output = x * tl.sigmoid(x)
    # Store the output
    tl.store(output_ptr + n + offset, output, (block_n, C * H * W))

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void matmul_kernel(
    const half* a, const half* b, half* c,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn,
    int block_size
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k += block_size) {
        float a_val = __half2float(a[m + k * stride_ak]);
        float b_val = __half2float(b[k * stride_bk + n * stride_bn]);
        acc += a_val * b_val;
    }
    c[m + n * stride_cn] = __float2half(acc);
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batch_norm_kernel(
    const half* x, const float* mean, const float* var, const float* gamma, const float* beta,
    half* output,
    int N, int C, int H, int W,
    float eps
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float mean_val = mean[0];
    float var_val = var[0];
    float gamma_val = gamma[0];
    float beta_val = beta[0];
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                float x_val = __half2float(x[n * C * H * W + c * H * W + h * W + w]);
                float norm = (x_val - mean_val) / sqrtf(var_val + eps);
                float output_val = gamma_val * norm + beta_val;
                output[n * C * H * W + c * H * W + h * W + w] = __float2half(output_val);
            }
        }
    }
}
"""

# Custom CUDA C++ kernel for bias addition
cpp_sources += """
__global__ void bias_add_kernel(
    const half* x, const float* bias,
    half* output,
    int N, int C, int H, int W
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float bias_val = bias[0];
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                float x_val = __half2float(x[n * C * H * W + c * H * W + h * W + w]);
                float output_val = x_val + bias_val;
                output[n * C * H * W + c * H * W + h * W + w] = __float2half(output_val);
            }
        }
    }
}
"""

# Custom CUDA C++ kernel for division
cpp_sources += """
__global__ void div_kernel(
    const half* x, half* output,
    int N, int C, int H, int W,
    float divide_value
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float divide_val = divide_value;
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                float x_val = __half2float(x[n * C * H * W + c * H * W + h * W + w]);
                float output_val = x_val / divide_val;
                output[n * C * H * W + c * H * W + h * W + w] = __float2half(output_val);
            }
        }
    }
}
"""

# Custom CUDA C++ kernel for Swish activation
cpp_sources += """
__global__ void swish_kernel(
    const half* x, half* output,
    int N, int C, int H, int W
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                float x_val = __half2float(x[n * C * H * W + c * H * W + h * W + w]);
                float sigmoid_val = 1.0f / (1.0f + expf(-x_val));
                float output_val = x_val * sigmoid_val;
                output[n * C * H * W + c * H * W + h * W + w] = __float2half(output_val);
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
        "matmul_kernel",
        "batch_norm_kernel",
        "bias_add_kernel",
        "div_kernel",
        "swish_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum
        self.bias_shape = bias_shape
        self.divide_value = divide_value
        self.register_buffer("bias", torch.randn(bias_shape, dtype=torch.bfloat16))
        self.register_buffer("gamma", torch.tensor([1.0], dtype=torch.float32))
        self.register_buffer("beta", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("mean", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("var", torch.tensor([1.0], dtype=torch.float32))

    def forward(self, x):
        # Matrix multiplication
        M, K = x.shape[0], self.in_features
        N, K = self.out_features, self.in_features
        # Launch matmul kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        matmul_kernel[grid](x, self.weight, self.output,
                            M, N, K,
                            x.stride(0), x.stride(1),
                            self.weight.stride(0), self.weight.stride(1),
                            self.output.stride(0), self.output.stride(1),
                            128)
        # Batch normalization
        N, C, H, W = self.output.shape
        batch_norm_kernel[grid](self.output, self.mean, self.var, self.gamma, self.beta,
                               self.output,
                               N, C, H, W,
                               self.bn_eps)
        # Bias addition
        bias_add_kernel[grid](self.output, self.bias,
                              self.output,
                              N, C, H, W)
        # Division
        div_kernel[grid](self.output, self.output,
                         N, C, H, W,
                         self.divide_value)
        # Swish activation
        swish_kernel[grid](self.output, self.output,
                           N, C, H, W)
        return self.output