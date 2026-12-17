import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * depth * height * width * out_channels)
    offset = tl.reshape(offset, (batch_size, depth, height, width, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input and compute output
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    output = input * scale_factor
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for batch normalization
@triton.jit
def batch_norm3d_kernel(
    input_ptr, output_ptr,
    gamma_ptr, beta_ptr,
    eps, momentum,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * depth * height * width * out_channels)
    offset = tl.reshape(offset, (batch_size, depth, height, width, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input and parameters
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    gamma = tl.load(gamma_ptr + offset, mask=mask, other=1.0)
    beta = tl.load(beta_ptr + offset, mask=mask, other=0.0)

    # Batch normalization
    mean = tl.mean(input, axis=(1, 2, 3, 4))
    var = tl.var(input, axis=(1, 2, 3, 4), eps=eps)
    inv_std = 1.0 / tl.sqrt(var + eps)
    output = (input - mean) * inv_std * gamma + beta
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for global average pooling
@triton.jit
def global_avg_pool3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * out_channels)
    offset = tl.reshape(offset, (batch_size, out_channels))
    offset = tl.where(mask, offset, tl.full_like(offset, -1))

    # Load input and compute average
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    avg = tl.sum(input, axis=(1, 2, 3, 4)) / (depth * height * width)
    tl.store(output_ptr + offset, avg, mask=mask)

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_transpose3d_kernel(
    const half* input, half* output,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int depth, int height, int width,
    float scale_factor
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int batch = idx / (depth * height * width * out_channels);
    int out_ch = (idx / (depth * height * width)) % out_channels;
    int z = (idx / (height * width)) % depth;
    int y = (idx / width) % height;
    int x = idx % width;

    int in_ch = (idx % in_channels);
    int out_idx = batch * depth * height * width * out_channels + z * height * width * out_channels + y * width * out_channels + x * out_channels + out_ch;
    int in_idx = batch * depth * height * width * in_channels + z * height * width * in_channels + y * width * in_channels + x * in_channels + in_ch;

    output[out_idx] = input[in_idx] * scale_factor;
}
"""

# Custom CUDA C++ kernel for batch normalization
cpp_sources += """
__global__ void batch_norm3d_kernel(
    const half* input, half* output,
    const half* gamma, const half* beta,
    float eps, float momentum,
    int in_channels, int out_channels,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int batch = idx / (depth * height * width * out_channels);
    int out_ch = (idx / (depth * height * width)) % out_channels;
    int z = (idx / (height * width)) % depth;
    int y = (idx / width) % height;
    int x = idx % width;

    int in_ch = (idx % in_channels);
    int in_idx = batch * depth * height * width * in_channels + z * height * width * in_channels + y * width * in_channels + x * in_channels + in_ch;
    int out_idx = batch * depth * height * width * out_channels + z * height * width * out_channels + y * width * out_channels + x * out_channels + out_ch;

    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < depth; ++i) {
        for (int j = 0; j < height; ++j) {
            for (int k = 0; k < width; ++k) {
                int idx_in = batch * depth * height * width * in_channels + i * height * width * in_channels + j * width * in_channels + k * in_channels + in_ch;
                float val = __half2float(input[idx_in]);
                mean += val;
                var += val * val;
            }
        }
    }
    mean /= (depth * height * width);
    var = (var / (depth * height * width)) - mean * mean;
    var = max(var, eps);

    float inv_std = 1.0f / sqrtf(var);
    float gamma_val = __half2float(gamma[out_ch]);
    float beta_val = __half2float(beta[out_ch]);

    float val = __half2float(input[in_idx]);
    float normalized = (val - mean) * inv_std;
    output[out_idx] = __float2half(normalized * gamma_val + beta_val);
}
"""

# Custom CUDA C++ kernel for global average pooling
cpp_sources += """
__global__ void global_avg_pool3d_kernel(
    const half* input, half* output,
    int in_channels, int out_channels,
    int batch_size, int depth, int height, int width
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int batch = idx / out_channels;
    int out_ch = idx % out_channels;

    float sum = 0.0f;
    for (int i = 0; i < depth; ++i) {
        for (int j = 0; j < height; ++j) {
            for (int k = 0; k < width; ++k) {
                int in_idx = batch * depth * height * width * in_channels + i * height * width * in_channels + j * width * in_channels + k * in_channels + out_ch;
                sum += __half2float(input[in_idx]);
            }
        }
    }
    float avg = sum / (depth * height * width);
    output[idx] = __float2half(avg);
}
"""

# Load the CUDA C++ kernels
model_new = load_inline(
    name="model_new",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=[
        "conv_transpose3d_kernel",
        "batch_norm3d_kernel",
        "global_avg_pool3d_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.eps = eps
        self.momentum = momentum

        # Register buffers for batch normalization
        self.register_buffer('gamma', torch.ones(out_channels, dtype=torch.bfloat16))
        self.register_buffer('beta', torch.zeros(out_channels, dtype=torch.bfloat16))

    def forward(self, x):
        # 3D transposed convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        scale_factor = self.scale_factor

        # Allocate output
        output = torch.empty_like(x)

        # Launch 3D transposed convolution kernel
        grid = (batch_size * depth * height * width * out_channels + 255) // 256
        model_new.conv_transpose3d_kernel(
            input_ptr=x.data_ptr(),
            output_ptr=output.data_ptr(),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=kernel_size // 2,
            dilation=1,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            scale_factor=scale_factor,
            grid=grid,
            block=(256, 1, 1)
        )

        # Batch normalization
        output = output.to(torch.float32)
        output = output.contiguous()
        output = output.view(batch_size * depth * height * width * out_channels)
        output = output.to(torch.float32)

        # Launch batch normalization kernel
        grid = (batch_size * depth * height * width * out_channels + 255) // 256
        model_new.batch_norm3d_kernel(
            input_ptr=output.data_ptr(),
            output_ptr=output.data_ptr(),
            gamma_ptr=self.gamma.data_ptr(),
            beta_ptr=self.beta.data_ptr(),
            eps=self.eps,
            momentum=self.momentum,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=grid,
            block=(256, 1, 1)
        )

        # Global average pooling
        output = output.view(batch_size, out_channels, depth, height, width)
        output = output.mean(dim=(2, 3, 4))
        output = output.to(torch.bfloat16)

        return output