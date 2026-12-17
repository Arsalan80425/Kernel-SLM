import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    in_channels,
    out_channels,
    kernel_size,
    stride,
    padding,
    dilation,
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    input_stride_d,
    input_stride_h,
    input_stride_w,
    input_stride_c,
    output_stride_d,
    output_stride_h,
    output_stride_w,
    output_stride_c,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INPUT_TYPE: tl.constexpr,
    OUTPUT_TYPE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    d = offset // (input_stride_d * input_stride_h * input_stride_w)
    offset = offset % (input_stride_d * input_stride_h * input_stride_w)
    h = offset // (input_stride_h * input_stride_w)
    offset = offset % (input_stride_h * input_stride_w)
    w = offset // input_stride_w
    offset = offset % input_stride_w

    # Compute the output index
    output_d = d * stride
    output_h = h * stride
    output_w = w * stride

    # Compute the input indices for each output position
    input_d_start = max(0, output_d - (kernel_size - 1) * dilation)
    input_d_end = min(input_d_start + kernel_size * dilation, input_d + (kernel_size - 1) * dilation)
    input_h_start = max(0, output_h - (kernel_size - 1) * dilation)
    input_h_end = min(input_h_start + kernel_size * dilation, input_h + (kernel_size - 1) * dilation)
    input_w_start = max(0, output_w - (kernel_size - 1) * dilation)
    input_w_end = min(input_w_start + kernel_size * dilation, input_w + (kernel_size - 1) * dilation)

    # Compute the output index
    output_d_idx = output_d
    output_h_idx = output_h
    output_w_idx = output_w

    # Initialize output
    output_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the kernel
    for kd in range(kernel_size):
        for kh in range(kernel_size):
            for kw in range(kernel_size):
                input_d = input_d_start + kd * dilation
                input_h = input_h_start + kh * dilation
                input_w = input_w_start + kw * dilation

                # Compute input index
                input_idx = (
                    input_d * input_stride_d +
                    input_h * input_stride_h +
                    input_w * input_stride_w +
                    tl.arange(0, GROUP_SIZE)
                )

                # Load input
                input_val = tl.load(input_ptr + input_idx, mask=input_idx < input_ptr.shape[0], other=0.0)

                # Load weight
                weight_idx = (
                    kd * kernel_size * kernel_size +
                    kh * kernel_size +
                    kw
                )
                weight_val = tl.load(weight_ptr + weight_idx, mask=weight_idx < weight_ptr.shape[0], other=0.0)

                # Multiply and accumulate
                output_val += input_val * weight_val

    # Add bias
    if bias_ptr is not None:
        bias_val = tl.load(bias_ptr, mask=0 <= bias_ptr.shape[0], other=0.0)
        output_val += bias_val

    # Cast to output type
    output_val = tl.to_float32(output_val) if INPUT_TYPE == tl.bfloat16 else output_val
    output_val = tl.to_float32(output_val) if OUTPUT_TYPE == tl.bfloat16 else output_val

    # Store output
    output_idx = (
        output_d_idx * output_stride_d +
        output_h_idx * output_stride_h +
        output_w_idx * output_stride_w +
        tl.arange(0, GROUP_SIZE)
    )
    tl.store(output_ptr + output_idx, output_val, mask=output_idx < output_ptr.shape[0])

# Custom CUDA C++ kernel for 3D transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_transpose3d_kernel(
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    const half* input,
    const half* weight,
    const half* bias,
    half* output,
    int input_stride_d,
    int input_stride_h,
    int input_stride_w,
    int input_stride_c,
    int output_stride_d,
    int output_stride_h,
    int output_stride_w,
    int output_stride_c,
    int block_size,
    int group_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid * block_size + threadIdx.y;
    int d = offset / (input_stride_d * input_stride_h * input_stride_w);
    offset = offset % (input_stride_d * input_stride_h * input_stride_w);
    int h = offset / (input_stride_h * input_stride_w);
    offset = offset % (input_stride_h * input_stride_w);
    int w = offset / input_stride_w;
    offset = offset % input_stride_w;

    int output_d = d * stride;
    int output_h = h * stride;
    int output_w = w * stride;

    int input_d_start = max(0, output_d - (kernel_size - 1) * dilation);
    int input_d_end = min(input_d_start + kernel_size * dilation, input_d + (kernel_size - 1) * dilation);
    int input_h_start = max(0, output_h - (kernel_size - 1) * dilation);
    int input_h_end = min(input_h_start + kernel_size * dilation, input_h + (kernel_size - 1) * dilation);
    int input_w_start = max(0, output_w - (kernel_size - 1) * dilation);
    int input_w_end = min(input_w_start + kernel_size * dilation, input_w + (kernel_size - 1) * dilation);

    half output_val = 0.0f;

    for (int kd = 0; kd < kernel_size; kd++) {
        for (int kh = 0; kh < kernel_size; kh++) {
            for (int kw = 0; kw < kernel_size; kw++) {
                int input_d = input_d_start + kd * dilation;
                int input_h = input_h_start + kh * dilation;
                int input_w = input_w_start + kw * dilation;

                int input_idx = input_d * input_stride_d + input_h * input_stride_h + input_w * input_stride_w + threadIdx.z;
                half input_val = input[input_idx];

                int weight_idx = kd * kernel_size * kernel_size + kh * kernel_size + kw;
                half weight_val = weight[weight_idx];

                output_val += input_val * weight_val;
            }
        }
    }

    if (bias != nullptr) {
        half bias_val = bias[0];
        output_val += bias_val;
    }

    int output_idx = output_d * output_stride_d + output_h * output_stride_h + output_w * output_stride_w + threadIdx.z;
    output[output_idx] = output_val;
}
"""

# Load the CUDA C++ kernel
conv_transpose3d_cuda = load_inline(
    name="conv_transpose3d_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose3d_kernel"],
    verbose=False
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

        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size, dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        bias = self.bias

        # Compute output dimensions
        output_depth = (depth - 1) * stride + kernel_size - 2 * padding
        output_height = (height - 1) * stride + kernel_size - 2 * padding
        output_width = (width - 1) * stride + kernel_size - 2 * padding

        # Initialize output
        output = torch.empty((batch_size, out_channels, output_depth, output_height, output_width), dtype=x.dtype, device=x.device)

        # Launch kernel
        grid_size = (batch_size * out_channels * output_depth * output_height * output_width + 255) // 256
        conv_transpose3d_cuda(
            torch.tensor([self.in_channels], device=x.device),
            torch.tensor([self.out_channels], device=x.device),
            torch.tensor([self.kernel_size], device=x.device),
            torch.tensor([self.stride], device=x.device),
            torch.tensor([self.padding], device=x.device),
            torch.tensor([self.dilation], device=x.device),
            x,
            self.weight,
            self.bias,
            output,
            torch.tensor([depth], device=x.device),
            torch.tensor([height], device=x.device),
            torch.tensor([width], device=x.device),
            torch.tensor([in_channels], device=x.device),
            torch.tensor([output_depth], device=x.device),
            torch.tensor([output_height], device=x.device),
            torch.tensor([output_width], device=x.device),
            torch.tensor([out_channels], device=x.device),
            torch.tensor([1], device=x.device),
            torch.tensor([1], device=x.device),
            torch.tensor([1], device=x.device),
            torch.tensor([1], device=x.device),
            grid=(grid_size, 1, 1),
            block=(256, 1, 1)
        )

        return output