import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups,
    int input_depth,
    int output_depth,
    int input_width,
    int output_width,
    int input_height,
    int output_height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_height * output_width * output_depth) {
        return;
    }

    // Calculate output indices
    int b = idx / (out_channels * output_height * output_width * output_depth);
    int remaining = idx % (out_channels * output_height * output_width * output_depth);
    int c = remaining / (output_height * output_width * output_depth);
    remaining %= (output_height * output_width * output_depth);
    int h = remaining / (output_width * output_depth);
    remaining %= (output_width * output_depth);
    int w = remaining / output_depth;
    int d = remaining % output_depth;

    // Calculate input indices
    int input_d_start = d * dilation - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float sum = 0.0f;

    // Iterate over kernel elements
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = input_d_start + kd * dilation;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh * dilation;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw * dilation;
                if (input_w < 0 || input_w >= input_width) continue;

                // Calculate input channel index
                int input_c = c * in_channels / groups + (input_d * input_height * input_width + input_h * input_width + input_w) % in_channels / groups;

                // Get weight and bias
                int weight_idx = c * in_channels * kernel_size * kernel_size * kernel_size + input_c * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw;
                float weight_val = weight[weight_idx];
                float bias_val = bias ? bias[c] : 0.0f;

                // Get input value
                int input_idx = b * in_channels * input_height * input_width * input_depth + input_c * input_height * input_width * input_depth + input_h * input_width * input_depth + input_w * input_depth + input_d;
                sum += input[input_idx] * weight_val;

                // Apply bias
                sum += bias_val;
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int input_depth = input.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth + 2 * padding - dilation) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation) / stride + 1;

    // Create output tensor
    auto output = torch::empty({batch_size, weight.size(0), output_height, output_width, output_depth}, input.options());

    // Get parameters
    int kernel_size = weight.size(2);
    int groups = in_channels / weight.size(1);

    // Launch kernel
    int num_elements = batch_size * weight.size(0) * output_height * output_width * output_depth;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_depth,
        output_depth,
        input_width,
        output_width,
        input_height,
        output_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            self.conv3d.stride[1],
            self.conv3d.padding[1],
            self.conv3d.dilation[1]
        )