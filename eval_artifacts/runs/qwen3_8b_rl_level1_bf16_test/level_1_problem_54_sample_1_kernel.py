import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D convolution CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input, 
    const float* weight, 
    const float* bias, 
    float* output, 
    int batch_size, 
    int in_channels, 
    int out_channels, 
    int kernel_size, 
    int stride, 
    int padding, 
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * out_depth * out_width * out_height);
    int rem = idx % (out_channels * out_depth * out_width * out_height);
    int c_out = rem / (out_depth * out_width * out_height);
    rem %= (out_depth * out_width * out_height);
    int d_out = rem / (out_width * out_height);
    rem %= (out_width * out_height);
    int w_out = rem / out_height;
    int h_out = rem % out_height;

    // Calculate input window indices
    int d_in_start = d_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    int h_in_start = h_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_in = d_in_start + kd * dilation;
            if (d_in < 0 || d_in >= input_depth) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw * dilation;
                if (w_in < 0 || w_in >= input_width) continue;
                for (int kh = 0; kh < kernel_size; ++kh) {
                    int h_in = h_in_start + kh * dilation;
                    if (h_in < 0 || h_in >= input_height) continue;

                    int input_idx = ((n * in_channels + c_in) * input_depth + d_in) * input_width * input_height + 
                                   w_in * input_height + h_in;
                    int weight_idx = (c_out * in_channels + c_in) * kernel_size * kernel_size * kernel_size + 
                                   kd * kernel_size * kernel_size + kw * kernel_size + kh;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    sum += (bias ? bias[c_out] : 0.0f);
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input, 
    torch::Tensor weight, 
    torch::Tensor bias,
    int stride, 
    int padding
) {
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(1);

    auto output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int output_elements = output.numel();
    int block_size = 256;
    int grid_size = (output_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Compile and load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], device=x.device),
            self.conv3d.stride[0],
            self.conv3d.padding[0]
        )