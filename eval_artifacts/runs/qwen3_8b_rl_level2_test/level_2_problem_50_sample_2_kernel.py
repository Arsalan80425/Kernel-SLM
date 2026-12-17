import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_avg_pool_bias_scale_kernel(
    const float* input, float* output,
    int in_channels, int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_size, int stride, int padding,
    float scale1, float scale2,
    const float* bias,
    int output_depth, int output_height, int output_width,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int c = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int dw = remainder / (output_height * output_width);
    int remainder2 = remainder % (output_height * output_width);
    int dh = remainder2 / output_width;
    int dw2 = remainder2 % output_width;

    // Calculate input window start positions
    int input_dw_start = dw2 - padding;
    int input_dh_start = dh - padding;
    int input_depth_start = dw - padding;

    // Check if window is within bounds
    bool valid = true;
    for (int d = 0; d < kernel_size; ++d) {
        int input_d = input_depth_start + d;
        if (input_d < 0 || input_d + kernel_size > input_depth) {
            valid = false;
            break;
        }
    }
    for (int h = 0; h < kernel_size; ++h) {
        int input_h = input_dh_start + h;
        if (input_h < 0 || input_h + kernel_size > input_height) {
            valid = false;
            break;
        }
    }
    for (int w = 0; w < kernel_size; ++w) {
        int input_w = input_dw_start + w;
        if (input_w < 0 || input_w + kernel_size > input_width) {
            valid = false;
            break;
        }
    }

    if (!valid) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate sum of input window
    float sum = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        int input_d = input_depth_start + d;
        for (int h = 0; h < kernel_size; ++h) {
            int input_h = input_dh_start + h;
            for (int w = 0; w < kernel_size; ++w) {
                int input_w = input_dw_start + w;
                int input_idx = (c * input_depth * input_height * input_width) +
                                (input_d * input_height * input_width) +
                                (input_h * input_width) + input_w;
                sum += input[input_idx];
            }
        }
    }

    // Apply operations
    float avg = sum / (kernel_size * kernel_size * kernel_size);
    avg *= scale1;
    avg += bias[c];
    output[idx] = avg * scale2;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    float scale1,
    float scale2,
    torch::Tensor bias
) {
    // Calculate output dimensions
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({input.size(0), out_channels, output_depth, output_height, output_width}, input.options());
    int total_elements = output.numel();
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_avg_pool_bias_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels,
        input_depth, input_height, input_width,
        kernel_size, stride, padding,
        scale1, scale2,
        bias.const_data_ptr<float>(),
        output_depth, output_height, output_width,
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    float scale1,
    float scale2,
    torch::Tensor bias
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.scale1.item(),
            self.scale2.item(),
            self.bias
        )