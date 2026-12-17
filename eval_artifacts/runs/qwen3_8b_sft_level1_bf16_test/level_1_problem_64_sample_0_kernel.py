import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(const float* input, const float* weight, float* output, 
                                       int num_channels, int kernel_size, int stride, 
                                       int padding, int output_padding, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int channel = idx % num_channels;
    int input_length = (idx / num_channels) % input_stride;
    int batch = idx / (num_channels * input_stride);

    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int input_idx = batch * num_channels * input_stride + channel * input_stride + input_length - i;
        if (input_idx >= 0 && input_idx < input_numel) {
            sum += input[input_idx] * weight[channel * kernel_size + i];
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, 
                                    int stride, int padding, int output_padding) {
    int num_channels = input.size(1);
    int input_stride = input.size(2);
    int input_numel = input.numel();
    int output_stride = input_stride * stride;
    int output_length = (input_stride + 2 * padding + output_padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), num_channels, output_length}, input.options());
    int num_elements = output.numel();

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        num_channels, kernel_size, stride, padding, output_padding, num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, 
                                    int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(x, self.conv1d_transpose.weight, 
                                                       self.conv1d_transpose.stride[0], 
                                                       self.conv1d_transpose.padding[0], 
                                                       self.conv1d_transpose.output_padding[0])