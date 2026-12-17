import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input, float* output,
    int input_channels, int input_depth, int input_width, int input_height,
    int output_channels, int output_depth, int output_width, int output_height,
    int kernel_size,
    const float* weight, const float* bias,
    int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * output_depth * output_width * output_height;
    if (idx >= total_elements) return;

    // Calculate output channel, depth, width, height
    int c_out = idx / (output_depth * output_width * output_height);
    int remainder = idx % (output_depth * output_width * output_height);
    int d_out = remainder / (output_width * output_height);
    remainder %= (output_width * output_height);
    int w_out = remainder / output_height;
    int h_out = remainder % output_height;

    // Calculate input window start indices
    int d_in_start = d_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    int h_in_start = h_out * stride - padding;

    // Compute sum for all kernel elements
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd * dilation;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw * dilation;
            if (w_in < 0 || w_in >= input_width) continue;

            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = h_in_start + kh * dilation;
                if (h_in < 0 || h_in >= input_height) continue;

                // Calculate input channel index
                int c_in = c_out * input_channels / output_channels;
                int c_in_offset = c_out * input_channels % output_channels;

                // Get weight index
                int weight_idx = c_in_offset * kernel_size * kernel_size * kernel_size +
                                 kd * kernel_size * kernel_size +
                                 kw * kernel_size +
                                 kh;
                
                // Get input index
                int input_idx = (c_in * input_depth * input_width * input_height) +
                                d_in * input_width * input_height +
                                w_in * input_height +
                                h_in;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    // Add bias if present
    if (bias) sum += bias[c_out];

    // Write output
    int output_idx = c_out * output_depth * output_width * output_height +
                     d_out * output_width * output_height +
                     w_out * output_height +
                     h_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding, int dilation
) {
    // Calculate output dimensions
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);
    
    int kernel_size = weight.size(2);
    
    int output_depth = (input_depth + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    
    auto output = torch::empty({input.size(0), weight.size(0), output_depth, output_width, output_height}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels, input_depth, input_width, input_height,
        weight.size(0), output_depth, output_width, output_height,
        kernel_size,
        weight.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        stride, padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load CUDA extension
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
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype),
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.dilation[0]
        )