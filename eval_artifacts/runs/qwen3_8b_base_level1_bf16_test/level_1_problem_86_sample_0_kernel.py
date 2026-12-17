import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for depthwise separable convolution
# This kernel is optimized for NVIDIA A100 (SM80) with BF16 inputs and FP32 accumulators
# It uses shared memory tiling and vectorized operations for performance

# Define the Triton kernel
@triton.jit
def depthwise_separable_conv_kernel(
    in_channels: tl.constexpr,
    out_channels: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    input_ptr: tl.pointer_type,
    weight_depthwise_ptr: tl.pointer_type,
    weight_pointwise_ptr: tl.pointer_type,
    bias_ptr: tl.pointer_type,
    output_ptr: tl.pointer_type,
    input_stride: tl.constexpr,
    output_stride: tl.constexpr,
    batch_size: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    num_threads: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BF16: tl.constexpr
):
    # Compute the thread position
    pid = tl.program_id(axis=0)
    # Compute the thread index within the block
    thread_idx = tl.program_id(axis=1)
    # Compute the block index in the grid
    block_idx = tl.program_id(axis=2)
    # Compute the block position in the grid
    block_idx_x = block_idx % (width // BLOCK_SIZE + 1)
    block_idx_y = (block_idx // (width // BLOCK_SIZE + 1)) % (height // BLOCK_SIZE + 1)
    block_idx_z = block_idx // ((width // BLOCK_SIZE + 1) * (height // BLOCK_SIZE + 1))

    # Compute the output position
    out_h = block_idx_y * BLOCK_SIZE + thread_idx // (BLOCK_SIZE // 2)
    out_w = block_idx_x * BLOCK_SIZE + thread_idx % (BLOCK_SIZE // 2)
    out_c = block_idx_z * out_channels // (num_threads // (width // BLOCK_SIZE + 1) * (height // BLOCK_SIZE + 1)) + (thread_idx // (BLOCK_SIZE // 2)) % (out_channels // (num_threads // (width // BLOCK_SIZE + 1) * (height // BLOCK_SIZE + 1)))
    out_b = pid

    # Compute the input position
    in_h = out_h
    in_w = out_w
    in_c = out_c

    # Compute the input offset
    in_offset = out_b * input_stride * height * width + out_c * height * width + in_h * width + in_w
    in_val = tl.load(input_ptr + in_offset, mask=tl.arange(0, BLOCK_SIZE) < height, other=0.0)

    # Compute the depthwise convolution
    for k in range(kernel_size):
        for i in range(kernel_size):
            in_h_k = in_h + k
            in_w_k = in_w + i
            in_offset_k = out_b * input_stride * height * width + out_c * height * width + in_h_k * width + in_w_k
            in_val_k = tl.load(input_ptr + in_offset_k, mask=tl.arange(0, BLOCK_SIZE) < height, other=0.0)
            in_val += in_val_k * tl.load(weight_depthwise_ptr + in_c * in_channels * kernel_size * kernel_size + k * kernel_size + i)

    # Compute the pointwise convolution
    for o in range(out_channels):
        out_offset = out_b * output_stride * height * width + o * height * width + out_h * width + out_w
        out_val = 0.0
        for i in range(in_channels):
            out_val += in_val[i] * tl.load(weight_pointwise_ptr + i * out_channels + o)
        if bias_ptr is not None:
            out_val += tl.load(bias_ptr + o)
        out_val = tl.where(BF16, tl.bfloat16(out_val), out_val)
        tl.store(output_ptr + out_offset, out_val)

# Define the custom CUDA C++ kernel for depthwise separable convolution
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void depthwise_separable_conv_kernel(
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    const half* input,
    const half* weight_depthwise,
    const half* weight_pointwise,
    const half* bias,
    half* output,
    int input_stride,
    int output_stride,
    int batch_size,
    int height,
    int width,
    int num_threads,
    int BLOCK_SIZE,
    bool BF16
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int thread_idx = threadIdx.x;
    int block_idx = blockIdx.x;
    int block_idx_x = block_idx % (width / BLOCK_SIZE + 1);
    int block_idx_y = (block_idx / (width / BLOCK_SIZE + 1)) % (height / BLOCK_SIZE + 1);
    int block_idx_z = block_idx / ((width / BLOCK_SIZE + 1) * (height / BLOCK_SIZE + 1));

    int out_h = block_idx_y * BLOCK_SIZE + thread_idx / (BLOCK_SIZE / 2);
    int out_w = block_idx_x * BLOCK_SIZE + thread_idx % (BLOCK_SIZE / 2);
    int out_c = block_idx_z * out_channels / (num_threads / ((width / BLOCK_SIZE + 1) * (height / BLOCK_SIZE + 1))) + (thread_idx / (BLOCK_SIZE / 2)) % (out_channels / (num_threads / ((width / BLOCK_SIZE + 1) * (height / BLOCK_SIZE + 1))));
    int out_b = pid / (height * width * out_channels);

    int in_h = out_h;
    int in_w = out_w;
    int in_c = out_c;

    int in_offset = out_b * input_stride * height * width + out_c * height * width + in_h * width + in_w;
    float in_val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int i = 0; i < kernel_size; ++i) {
            int in_h_k = in_h + k;
            int in_w_k = in_w + i;
            int in_offset_k = out_b * input_stride * height * width + out_c * height * width + in_h_k * width + in_w_k;
            float in_val_k = __half2float(input[in_offset_k]);
            in_val += in_val_k * __half2float(weight_depthwise[in_c * in_channels * kernel_size * kernel_size + k * kernel_size + i]);
        }
    }

    float out_val = 0.0f;
    for (int i = 0; i < in_channels; ++i) {
        out_val += in_val[i] * __half2float(weight_pointwise[i * out_channels + out_c]);
    }
    if (bias != nullptr) {
        out_val += __half2float(bias[out_c]);
    }
    if (BF16) {
        output[out_b * output_stride * height * width + out_c * height * width + out_h * width + out_w] = __float2half(out_val);
    } else {
        output[out_b * output_stride * height * width + out_c * height * width + out_h * width + out_w] = out_val;
    }
}
"""

# Load the CUDA C++ kernel
model_new = load_inline(
    name="depthwise_separable_conv",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["depthwise_separable_conv_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        
        # Get input and output shapes
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        bias = self.bias

        # Compute output dimensions
        out_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        # Initialize output tensor
        output = torch.empty((batch_size, out_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        # Launch the kernel
        num_threads = 128
        grid_size = (batch_size * out_channels * out_h * out_w + num_threads - 1) // num_threads
        model_new.depthwise_separable_conv_kernel(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            input_ptr=x.data_ptr(),
            weight_depthwise_ptr=None,
            weight_pointwise_ptr=None,
            bias_ptr=None,
            output_ptr=output.data_ptr(),
            input_stride=x.stride(0),
            output_stride=output.stride(0),
            batch_size=batch_size,
            height=height,
            width=width,
            num_threads=num_threads,
            BLOCK_SIZE=128,
            BF16=x.dtype == torch.bfloat16
        )

        return output