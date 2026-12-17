```python
import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D convolution
@triton.jit
def conv3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_d = offset // (H * W)
    o_h = (offset // W) % H
    o_w = offset % W

    # Compute the input indices
    input_indices = []
    for d in range(K):
        for h in range(K):
            for w in range(K):
                i_d = o_d + d - P
                i_h = o_h + h - P
                i_w = o_w + w - P
                if i_d >= 0 and i_d < D and i_h >= 0 and i_h < H and i_w >= 0 and i_w < W:
                    input_indices.append((i_d, i_h, i_w))

    # Load input values
    input_vals = []
    for i_d, i_h, i_w in input_indices:
        input_vals.append(tl.load(input_ptr + (i_d * H * W + i_h * W + i_w) * C + tl.arange(0, C)))

    # Compute the convolution
    output = tl.zeros((out_channels, BLOCK_SIZE), dtype=tl.float32)
    for c in range(out_channels):
        for i in range(BLOCK_SIZE):
            val = 0.0
            for ch in range(in_channels):
                val += input_vals[i] * (1.0 / (K * K * K))  # Assuming uniform weights
            output[c, i] = val

    # Store output
    for c in range(out_channels):
        for i in range(BLOCK_SIZE):
            tl.store(output_ptr + (o_d * H * W + o_h * W + o_w) * out_channels + c, output[c, i])

# Triton kernel for max pooling
@triton.jit
def max_pool3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_d = offset // (H * W)
    o_h = (offset // W) % H
    o_w = offset % W

    # Compute the input indices
    input_indices = []
    for d in range(K):
        for h in range(K):
            for w in range(K):
                i_d = o_d + d - P
                i_h = o_h + h - P
                i_w = o_w + w - P
                if i_d >= 0 and i_d < D and i_h >= 0 and i_h < H and i_w >= 0 and i_w < W:
                    input_indices.append((i_d, i_h, i_w))

    # Load input values
    input_vals = []
    for i_d, i_h, i_w in input_indices:
        input_vals.append(tl.load(input_ptr + (i_d * H * W + i_h * W + i_w) * C + tl.arange(0, C)))

    # Compute the max
    output = tl.zeros((BLOCK_SIZE), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        val = -float('inf')
        for ch in range(in_channels):
            val = tl.max(val, input_vals[i])
        output[i] = val

    # Store output
    for i in range(BLOCK_SIZE):
        tl.store(output_ptr + (o_d * H * W + o_h * W + o_w) * out_channels + i, output[i])

# Triton kernel for log sum exp
@triton.jit
def log_sum_exp_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_d = offset // (H * W)
    o_h = (offset // W) % H
    o_w = offset % W

    # Compute the input indices
    input_indices = []
    for d in range(K):
        for h in range(K):
            for w in range(K):
                i_d = o_d + d - P
                i_h = o_h + h - P
                i_w = o_w + w - P
                if i_d >= 0 and i_d < D and i_h >= 0 and i_h < H and i_w >= 0 and i_w < W:
                    input_indices.append((i_d, i_h, i_w))

    # Load input values
    input_vals = []
    for i_d, i_h, i_w in input_indices:
        input_vals.append(tl.load(input_ptr + (i_d * H * W + i_h * W + i_w) * C + tl.arange(0, C)))

    # Compute the log sum exp
    max_val = -float('inf')
    sum_exp = 0.0
    for i in range(BLOCK_SIZE):
        val = input_vals[i]
        max_val = tl.max(max_val, val)
        sum_exp += tl.exp(val - max_val)

    # Store output
    tl.store(output_ptr + (o_d * H * W + o_h * W + o_w), tl.log(max_val) + tl.log(sum_exp))

# Triton kernel for ReLU
@triton.jit
def relu_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_d = offset // (H * W)
    o_h = (offset // W) % H
    o_w = offset % W

    # Compute the input indices
    input_indices = []
    for d in range(K):
        for h in range(K):
            for w in range(K):
                i_d = o_d + d - P
                i_h = o_h + h - P
                i_w = o_w + w - P
                if i_d >= 0 and i_d < D and i_h >= 0 and i_h < H and i_w >= 0 and i_w < W:
                    input_indices.append((i_d, i_h, i_w))

    # Load input values
    input_vals = []
    for i_d, i_h, i_w in input_indices:
        input_vals.append(tl.load(input_ptr + (i_d * H * W + i_h * W + i_w) * C + tl.arange(0, C)))

    # Compute the ReLU
    output = tl.zeros((BLOCK_SIZE), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        output[i] = tl.max(input_vals[i], 0.0)

    # Store output
    for i in range(BLOCK_SIZE):
        tl.store(output_ptr + (o_d * H * W + o_h * W + o_w) * out_channels + i, output[i])

# Custom CUDA C++ kernels for the model
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <vector>
#include <cmath>

__global__ void conv3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int N, int C, int D, int H, int W,
    int K, int S, int P
) {
    int block_id = blockIdx.x;
    int offset = block_id * blockDim.x + threadIdx.x;
    int o_d = offset / (H * W);
    int o_h = (offset / W) % H;
    int o_w = offset % W;

    float val = 0.0;
    for (int d = 0; d < K; ++d) {
        for (int h = 0; h < K; ++h) {
            for (int w = 0; w < K; ++w) {
                int i_d = o_d + d - P;
                int i_h = o_h + h - P;
                int i_w = o_w + w - P;
                if (i_d >= 0 && i_d < D && i_h >= 0 && i_h < H && i_w >= 0 && i_w < W) {
                    for (int ch = 0; ch < in_channels; ++ch) {
                        val += input[(i_d * H * W + i_h * W + i_w) * C + ch];
                    }
                }
            }
        }
    }
    val /= (float)(K * K * K);
    output[(o_d * H * W + o_h * W + o_w) * out_channels] = val;
}

__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int N, int C, int D, int H, int W,
    int K, int S, int P
) {
    int block_id = blockIdx.x;
    int offset = block_id * blockDim.x + threadIdx.x;
    int o_d = offset / (H * W);
    int o_h = (offset / W) % H;
    int o_w = offset % W;

    float max_val = -std::numeric_limits<float>::infinity();
    for (int d = 0; d < K; ++d) {
        for (int h = 0; h < K; ++h) {
            for (int w = 0; w < K; ++w) {
                int i_d = o_d + d - P;
                int i_h = o_h + h - P;
                int i_w = o_w + w - P;
                if (i_d >= 0 && i_d < D && i_h >= 0 && i_h < H && i_w >= 0 && i_w < W) {
                    for (int ch = 0; ch < in_channels; ++ch) {
                        max_val = std::max(max_val, input[(i_d * H * W + i_h * W + i_w) * C + ch]);
                    }
                }
            }
        }
    }
    output[(o_d * H * W + o_h * W + o_w) * out_channels] = max_val;
}

__global__ void log_sum_exp_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int N, int C, int D, int H, int W,
    int K, int S, int P
) {
    int block_id = blockIdx.x;
    int offset = block_id * blockDim.x + threadIdx.x;
    int o_d = offset / (H * W);
    int o_h = (offset / W) % H;
    int o_w = offset % W;

    float max_val = -std::numeric_limits<float>::infinity();
    float sum_exp = 0.0;
    for (int d = 0; d < K; ++d) {
        for (int h = 0; h < K; ++h) {
            for (int w = 0; w < K; ++w) {
                int i_d = o_d + d - P;
                int i_h = o_h + h - P;
                int i_w = o_w + w - P;
                if (i_d >= 0 && i_d < D && i_h >= 0 && i_h < H && i_w >= 0 && i_w < W) {
                    for (int ch = 0; ch < in_channels; ++ch) {
                        max_val = std::max(max_val, input[(i_d * H * W + i_h * W + i_w) * C + ch]);
                        sum_exp += std::exp(input[(i_d * H * W + i_h * W + i_w) * C + ch] - max_val);
                    }
                }
            }
        }
    }
    output[(o_d * H * W + o_h * W + o_w)] = std::log(max_val) + std::log(sum_exp);
}

__global__ void relu_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding,
    int N, int C, int D, int H, int W,
    int K, int S, int P
) {
    int block_id = blockIdx.x;
    int offset = block_id * blockDim.x + threadIdx.x;
    int o_d = offset / (H * W);
    int o_h = (offset / W) % H;
    int o_w = offset % W;

    float val = 0.0;
    for (int d = 0; d < K; ++d) {
        for (int h = 0; h < K; ++h) {
            for (int w = 0; w < K; ++w) {
                int i_d = o_d + d - P;
                int i_h = o_h + h - P;
                int i_w = o_w + w - P;
                if (i_d >= 0 && i_d < D && i_h >= 0 && i_h < H && i_w >= 0 && i_w < W) {
                    for (int ch = 0; ch < in_channels; ++ch) {
                        val += input[(i_d * H * W + i_h * W + i_w) * C + ch];
                    }
                }
            }
        }
    }
    val = std::max(val, 0.0f);
    output[(o_d * H * W + o_h * W + o_w) * out_channels] = val;
}
"""

# Load the CUDA C++ kernels
conv3d_kernel_cuda = load_inline(
    name="conv3d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv3d_kernel"],
    verbose=False
)

max_pool3d_kernel_cuda = load_inline(
    name="max_pool3d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["max_pool3d_kernel"],
    verbose=False
)

log_sum_exp_kernel_cuda = load_inline(
    name="log_sum_exp_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["log_sum_exp_kernel"],
    verbose=False
)

relu_kernel_cuda = load_inline(
    name="relu_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["relu_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # Conv3d
        batch_size, in_channels, depth, height, width = x.shape
        out_depth = (depth + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        output = torch.empty(
            batch_size, self.out_channels, out_depth, out_height, out_width,
            dtype=x.dtype, device=x.device
        )

        grid = (out_depth * out_height * out_width, )
        conv3d_kernel_cuda(
            input_ptr=x.data_ptr(),
            output_ptr=output.data_ptr(),
            in_channels=in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            N=batch_size,
            C=in_channels,
            D=depth,
            H=height,
            W=width,
            K=self.kernel_size,
            S=self.stride,
            P=self.padding,
            grid=grid,
            block=(1024, 1, 1)
        )

        # Max Pool3d
        output = output.view(batch_size, self.out_channels, out_depth, out_height, out_width)
        out_depth = (out_depth + 2 * self.padding - 2) // 2 + 1
        out_height = (out_height + 2 * self.padding - 2) // 2 + 1
        out_width = (out_width + 2 * self.padding - 2) // 2 + 1

        output = torch.empty(
            batch_size, self.out_channels, out_depth, out_height, out_width,
            dtype=x.dtype, device=x.device
        )

        grid = (out_depth * out_height * out_width, )
        max_pool3d_kernel_cuda(
            input_ptr=output.data_ptr(),
            output_ptr=output.data_ptr(),
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=2,
            stride=2,
            padding=0,
            N=batch_size,
            C=self.out_channels,
            D=out_depth,
            H=out_height,
            W=out_width,
            K=2,
            S=2,
            P=0,
            grid=grid,
            block=(1024, 1, 1)
        )

        # Log