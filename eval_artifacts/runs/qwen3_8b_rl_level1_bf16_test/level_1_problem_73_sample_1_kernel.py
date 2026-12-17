import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(const float* input, const float* weight, float* output, 
                                       int in_channels, int out_channels, int kernel_size, 
                                       int stride, int padding, int groups, int num_elements, 
                                       int total_elements, const float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int output_idx = idx;
    int batch = output_idx / (out_channels * kernel_size * kernel_size * kernel_size);
    int remaining = output_idx % (out_channels * kernel_size * kernel_size * kernel_size);
    int ch_out = remaining / (kernel_size * kernel_size * kernel_size);
    remaining %= (kernel_size * kernel_size * kernel_size);
    int d_out = remaining / (kernel_size * kernel_size);
    remaining %= (kernel_size * kernel_size);
    int h_out = remaining / kernel_size;
    int w_out = remaining % kernel_size;

    int start_d = d_out * stride - padding;
    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        int input_d = start_d + d;
        if (input_d < 0 || input_d >= in_channels) continue;

        for (int h = 0; h < kernel_size; ++h) {
            int input_h = start_h + h;
            if (input_h < 0 || input_h >= in_channels) continue;

            for (int w = 0; w < kernel_size; ++w) {
                int input_w = start_w + w;
                if (input_w < 0 || input_w >= in_channels) continue;

                int input_idx = batch * in_channels * in_channels * in_channels + input_d * in_channels * in_channels + input_h * in_channels + input_w;
                sum += input[input_idx] * weight[ch_out * in_channels * kernel_size * kernel_size + input_d * kernel_size * kernel_size + input_h * kernel_size + input_w];
            }
        }
    }

    if (bias) {
        sum += bias[ch_out];
    }

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, 
                                   torch::Tensor bias, int kernel_size, 
                                   int stride, int padding, int groups) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int total_elements = input.size(0) * out_channels * 
                         (input.size(2) + 2 * padding) * 
                         (input.size(3) + 2 * padding) * 
                         (input.size(4) + 2 * padding);

    auto output = torch::empty({input.size(0), out_channels, 
                                input.size(2) + 2 * padding, 
                                input.size(3) + 2 * padding, 
                                input.size(4) + 2 * padding}, 
                               input.options());

    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels, kernel_size,
        stride, padding, groups,
        in_channels * kernel_d * kernel_h * kernel_w,
        total_elements,
        bias ? bias.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, 
                                   torch::Tensor bias, int kernel_size, 
                                   int stride, int padding, int groups);
"""

# Load the CUDA extension
conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), 
                                                  stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv_transpose3d.kernel_size[0]
        stride = self.conv_transpose3d.stride[0]
        padding = self.conv_transpose3d.padding[0]
        groups = self.conv_transpose3d.groups
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else None
        return conv_transpose3d_cuda.conv_transpose3d_cuda(x, self.conv_transpose3d.weight, bias, kernel_size, stride, padding, groups)