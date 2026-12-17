import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void gelu_add_kernel(const float* input, const float* bias, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = 0.5f * input[idx] * (1.0f + tanhf(0.7978845608f * (input[idx] + 0.044715f * input[idx] * input[idx] * input[idx])));
        output[idx] += bias[0];
    }
}

torch::Tensor gelu_add_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_add_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, int64_t output_padding) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int K = weight.size(2);
    int L = weight.size(3);

    int H_out = (H_in - 1) * stride[0] + K - 2 * padding[0] + output_padding;
    int W_out = (W_in - 1) * stride[1] + K - 2 * padding[1] + output_padding;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K, L,
        stride[0], stride[1],
        padding[0], padding[1],
        output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, int64_t output_padding);
torch::Tensor gelu_add_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_cuda', 'gelu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv_transpose.weight
        stride = [self.conv_transpose.stride[0], self.conv_transpose.stride[1]]
        padding = [self.conv_transpose.padding[0], self.conv_transpose.padding[1]]
        x = custom_ops.conv_transpose_cuda(x, weight, stride, padding, self.conv_transpose.output_padding)
        x = custom_ops.gelu_add_cuda(x, self.bias)
        return x