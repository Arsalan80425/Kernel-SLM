import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output, 
                              int batch_size, int in_channels, int out_channels,
                              int input_depth, int input_width, int input_height,
                              int kernel_size, int stride, int padding,
                              int output_depth, int output_width, int output_height,
                              int groups) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_depth * output_width * output_height;
    if (thread_idx >= total_elements) return;

    // Calculate output indices
    int n = thread_idx / (out_channels * output_depth * output_width * output_height);
    int rem = thread_idx % (out_channels * output_depth * output_width * output_height);
    int c_out = rem / (output_depth * output_width * output_height);
    rem %= (output_depth * output_width * output_height);
    int d_out = rem / (output_width * output_height);
    rem %= (output_width * output_height);
    int h_out = rem / output_height;
    int w_out = rem % output_height;

    // Calculate input indices
    int start_d = d_out * stride - padding;
    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int c_in = c_out * groups + g;
        int weight_offset = g * in_channels * out_channels * kernel_size * kernel_size * kernel_size;
        float* weight_ptr = weight + weight_offset;

        for (int kd = 0; kd < kernel_size; ++kd) {
            int d = start_d + kd;
            if (d < 0 || d >= input_depth) continue;
            
            for (int kh = 0; kh < kernel_size; ++kh) {
                int h = start_h + kh;
                if (h < 0 || h >= input_height) continue;
                
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w = start_w + kw;
                    if (w < 0 || w >= input_width) continue;

                    int input_offset = n * in_channels * input_depth * input_width * input_height +
                                       c_in * input_depth * input_width * input_height +
                                       d * input_width * input_height +
                                       h * input_height +
                                       w;
                    
                    for (int i = 0; i < kernel_size; ++i) {
                        for (int j = 0; j < kernel_size; ++j) {
                            for (int k = 0; k < kernel_size; ++k) {
                                sum += input[input_offset + i * input_width * input_height +
                                               j * input_height +
                                               k] * weight_ptr[i * kernel_size * kernel_size + j * kernel_size + k];
                            }
                        }
                    }
                }
            }
        }
    }

    int output_offset = n * out_channels * output_depth * output_width * output_height +
                        c_out * output_depth * output_width * output_height +
                        d_out * output_width * output_height +
                        h_out * output_height +
                        w_out;
    output[output_offset] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int stride, int padding, int kernel_size) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);
    
    int out_channels = weight.size(0);
    int kernel = kernel_size;
    int groups = in_channels;
    
    int output_depth = (input_depth + 2 * padding - kernel) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_depth, input_width, input_height,
        kernel_size, stride, padding,
        output_depth, output_width, output_height,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int stride, int padding, int kernel_size);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                               stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(x, self.conv3d.weight, self.conv3d.bias, 
                                      self.conv3d.stride[0], self.conv3d.padding[0], 
                                      self.conv3d.kernel_size[0])