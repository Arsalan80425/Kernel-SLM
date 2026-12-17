import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, 
    const float* weight, 
    float* output,
    int in_channels, 
    int out_channels, 
    int kernel_size, 
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups,
    int batch_size,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = batch_size * out_channels * output_depth * output_height * output_width;
    if (idx >= total_output_elements) return;

    // Decompose idx into n, c_out, d_out, h_out, w_out
    int n = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Compute group and channel indices
    int group = c_out / groups;
    int c_in = c_out % groups;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    // Calculate input indices using transpose conv formula
    int d_in_start = d_out * stride_d - dilation * (kernel_size - 1) - padding;
    int h_in_start = h_out * stride_h - dilation * (kernel_size - 1) - padding;
    int w_in_start = w_out * stride_w - dilation * (kernel_size - 1) - padding;

    // Apply padding and dilation
    d_in_start += padding;
    h_in_start += padding;
    w_in_start += padding;

    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int d_in = d_in_start + k * dilation;
        if (d_in < 0 || d_in >= input_depth) continue;
        
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + j * dilation;
            if (h_in < 0 || h_in >= input_height) continue;
            
            for (int i = 0; i < kernel_size; ++i) {
                int w_in = w_in_start + i * dilation;
                if (w_in < 0 || w_in >= input_width) continue;

                // Compute input position
                int input_offset = n * in_channels * input_depth * input_height * input_width +
                                   c_in * input_depth * input_height * input_width +
                                   d_in * input_height * input_width +
                                   h_in * input_width +
                                   w_in;

                // Compute weight position
                int weight_offset = group * (in_channels / groups) * kernel_size * kernel_size * kernel_size +
                                    c_in * kernel_size * kernel_size * kernel_size +
                                    k * kernel_size * kernel_size +
                                    j * kernel_size +
                                    i;

                sum += input[input_offset] * weight[weight_offset];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch_size, in_channels, depth, height, width)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (out_channels, in_channels/groups, kernel_size, kernel_size, kernel_size)");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int weight_depth = weight.size(3);
    int weight_height = weight.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth - 1) * stride - 2 * padding + kernel_size + output_padding;
    int output_height = (input_height - 1) * stride - 2 * padding + kernel_size + output_padding;
    int output_width = (input_width - 1) * stride - 2 * padding + kernel_size + output_padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        groups,
        batch_size,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, int dilation, int groups);
"""

# Load the CUDA extension
conv_transpose3d_extension = load_inline(
    name='conv_transpose3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_extension.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.groups
        )