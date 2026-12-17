import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 3D transposed convolution
@triton.jit
def triton_conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size, stride, padding,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the output position
    out_d = offset // (H * W * out_channels)
    out_h = (offset % (H * W * out_channels)) // (W * out_channels)
    out_w = (offset % (W * out_channels)) // out_channels
    out_c = offset % out_channels

    # Compute the input position
    in_d = out_d + (kernel_size - 1) // 2 - padding
    in_h = out_h + (kernel_size - 1) // 2 - padding
    in_w = out_w + (kernel_size - 1) // 2 - padding

    # Initialize output
    output = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(kernel_size):
        for j in range(kernel_size):
            for k in range(kernel_size):
                in_d_idx = in_d + i
                in_h_idx = in_h + j
                in_w_idx = in_w + k
                if in_d_idx >= 0 and in_d_idx < D and in_h_idx >= 0 and in_h_idx < H and in_w_idx >= 0 and in_w_idx < W:
                    in_offset = (in_d_idx * H * W + in_h_idx * W + in_w_idx) * in_channels
                    in_c = tl.arange(0, in_channels)
                    in_vals = tl.load(input_ptr + in_offset + in_c, mask=in_c < in_channels, other=0.0)
                    output += in_vals
    tl.store(output_ptr + offset, output)

# Triton kernel for layer normalization
@triton.jit
def triton_layer_norm_kernel(
    input_ptr, output_ptr,
    in_channels, eps,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the input position
    in_d = offset // (H * W * in_channels)
    in_h = (offset % (H * W * in_channels)) // (W * in_channels)
    in_w = (offset % (W * in_channels)) // in_channels
    in_c = offset % in_channels

    # Compute mean and variance
    mean = tl.zeros([1], dtype=tl.float32)
    var = tl.zeros([1], dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        in_offset = (in_d * H * W + in_h * W + in_w) * in_channels + in_c
        val = tl.load(input_ptr + in_offset, other=0.0)
        mean += val
        var += val * val
    mean /= BLOCK_SIZE
    var /= BLOCK_SIZE
    var = tl.sqrt(var - mean * mean + eps)

    # Normalize
    for i in range(BLOCK_SIZE):
        in_offset = (in_d * H * W + in_h * W + in_w) * in_channels + in_c
        val = tl.load(input_ptr + in_offset, other=0.0)
        norm_val = (val - mean) / var
        tl.store(output_ptr + in_offset, norm_val)

# Triton kernel for GELU activation
@triton.jit
def triton_gelu_kernel(
    input_ptr, output_ptr,
    in_channels,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the input position
    in_d = offset // (H * W * in_channels)
    in_h = (offset % (H * W * in_channels)) // (W * in_channels)
    in_w = (offset % (W * in_channels)) // in_channels
    in_c = offset % in_channels

    # Compute GELU
    in_offset = (in_d * H * W + in_h * W + in_w) * in_channels + in_c
    val = tl.load(input_ptr + in_offset, other=0.0)
    gelu_val = 0.5 * val * (1.0 + tl.erf(val / tl.sqrt(2.0)))
    tl.store(output_ptr + in_offset, gelu_val)

# Triton kernel for scaling
@triton.jit
def triton_scale_kernel(
    input_ptr, output_ptr,
    scaling_factor,
    in_channels,
    batch_size, D, H, W,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Compute the input position
    in_d = offset // (H * W * in_channels)
    in_h = (offset % (H * W * in_channels)) // (W * in_channels)
    in_w = (offset % (W * in_channels)) // in_channels
    in_c = offset % in_channels

    # Scale
    in_offset = (in_d * H * W + in_h * W + in_w) * in_channels + in_c
    val = tl.load(input_ptr + in_offset, other=0.0)
    scaled_val = val * scaling_factor
    tl.store(output_ptr + in_offset, scaled_val)

# Custom CUDA C++ extension for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_transpose3d_kernel(
    const half* input,
    half* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int D,
    int H,
    int W
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * D * H * W * out_channels) return;

    int out_d = idx / (H * W * out_channels);
    int out_h = (idx % (H * W * out_channels)) / (W * out_channels);
    int out_w = (idx % (W * out_channels)) / out_channels;
    int out_c = idx % out_channels;

    int in_d = out_d + (kernel_size - 1) / 2 - padding;
    int in_h = out_h + (kernel_size - 1) / 2 - padding;
    int in_w = out_w + (kernel_size - 1) / 2 - padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int in_d_idx = in_d + i;
                int in_h_idx = in_h + j;
                int in_w_idx = in_w + k;
                if (in_d_idx >= 0 && in_d_idx < D && in_h_idx >= 0 && in_h_idx < H && in_w_idx >= 0 && in_w_idx < W) {
                    int in_offset = (in_d_idx * H * W + in_h_idx * W + in_w_idx) * in_channels;
                    for (int c = 0; c < in_channels; ++c) {
                        sum += __half2float(input[in_offset + c]);
                    }
                }
            }
        }
    }
    output[idx] = __float2half(sum);
}
"""

# Load the custom CUDA C++ kernel
conv_transpose3d_kernel = load_inline(
    name="conv_transpose3d",
    cpp_sources=cpp_sources,
    functions=["conv_transpose3d_kernel"],
    verbose=False
)

# Custom CUDA C++ extension for layer normalization
cpp_sources_layer_norm = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void layer_norm_kernel(
    const half* input,
    half* output,
    int in_channels,
    float eps,
    int batch_size,
    int D,
    int H,
    int W
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * D * H * W * in_channels) return;

    int in_d = idx / (H * W * in_channels);
    int in_h = (idx % (H * W * in_channels)) / (W * in_channels);
    int in_w = (idx % (W * in_channels)) / in_channels;
    int in_c = idx % in_channels;

    float sum = 0.0f;
    for (int i = 0; i < H * W * in_channels; ++i) {
        sum += __half2float(input[i]);
    }
    float mean = sum / (H * W * in_channels);
    sum = 0.0f;
    for (int i = 0; i < H * W * in_channels; ++i) {
        sum += __half2float(input[i]) * __half2float(input[i]);
    }
    float var = sum / (H * W * in_channels) - mean * mean;
    var = sqrtf(var + eps);

    float val = __half2float(input[idx]);
    output[idx] = __float2half((val - mean) / var);
}
"""

# Load the custom CUDA C++ kernel
layer_norm_kernel = load_inline(
    name="layer_norm",
    cpp_sources=cpp_sources_layer_norm,
    functions=["layer_norm_kernel"],
    verbose=False
)

# Custom CUDA C++ extension for GELU activation
cpp_sources_gelu = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void gelu_kernel(
    const half* input,
    half* output,
    int in_channels,
    int batch_size,
    int D,
    int H,
    int W
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * D * H * W * in_channels) return;

    float val = __half2float(input[idx]);
    float gelu_val = 0.5 * val * (1.0 + erf(val / sqrtf(2.0)));
    output[idx] = __float2half(gelu_val);
}
"""

# Load the custom CUDA C++ kernel
gelu_kernel = load_inline(
    name="gelu",
    cpp_sources=cpp_sources_gelu,
    functions=["gelu_kernel"],
    verbose=False
)

# Custom CUDA C++ extension for scaling
cpp_sources_scale = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void scale_kernel(
    const half* input,
    half* output,
    float scaling_factor,
    int in_channels,
    int batch_size,
    int D,
    int H,
    int W
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size * D * H * W * in_channels) return;

    float val = __half2float(input[idx]);
    output[idx] = __float2half(val * scaling_factor);
}
"""

# Load the custom CUDA C++ kernel
scale_kernel = load_inline(
    name="scale",
    cpp_sources=cpp_sources_scale,
    functions=["scale_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.eps = eps
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, D, H, W = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        # Output shape calculation
        out_D = (D - 1) * stride + kernel_size
        out_H = (H - 1) * stride + kernel_size
        out_W = (W - 1) * stride + kernel_size

        output = torch.empty(batch_size, out_channels, out_D, out_H, out_W, dtype=x.dtype, device=x.device)

        # Launch 3D transposed convolution kernel
        grid = (batch_size * out_D * out_H * out_W,)
        conv_transpose3d_kernel(
            input=x.contiguous().view(-1),
            output=output.view(-1),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            batch_size=batch_size,
            D=D,
            H=H,
            W=W,
            grid=grid,
            block=(128, 1, 1),
            stream=torch.cuda.current_stream()
        )

        # Layer Normalization
        output = output.view(-1)
        layer_norm_kernel(
            input=output,
            output=output,
            in_channels=out_channels,
            eps=self.eps,
            batch_size=batch_size,
            D=out_D,
            H=out_H,
            W=out_W,
            grid=(batch_size * out_D * out_H * out_channels,),
            block=(128, 1, 1),
            stream=torch.cuda.current_stream()
        )

        # GELU Activation
        gelu_kernel(
            input=output,
            output=output,
            in_channels=out_channels,
            batch_size=batch_size,
            D=out_D,
            H=out_H,
            W=out_W,
            grid=(batch_size * out_D * out_H * out_channels,),
            block=(128, 1, 1),
            stream=torch.cuda.current_stream()
        )

        # Scaling
        scale_kernel(
            input=output,
            output=output,
            scaling_factor=self.scaling_factor,
            in_channels=out_channels,
            batch_size=batch_size,
            D=out_D,
            H=out_H,
            W=out_W,
            grid=(batch_size * out_D * out_H * out_channels,),
            block=(128, 1, 1),
            stream=torch.cuda.current_stream()
        )

        return output.view(batch_size, out_channels, out_D, out_H, out_W)