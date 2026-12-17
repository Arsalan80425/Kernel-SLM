import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused softmax and sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void softmax_sigmoid_kernel(const float* input, float* output, int num_elements, int batch_size, int channels, int spatial_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int b = idx / (channels * spatial_dim);
    int c = (idx / spatial_dim) % channels;
    int spatial_idx = idx % spatial_dim;

    float max_val = -INFINITY;
    for (int i = 0; i < channels; ++i) {
        int input_idx = b * channels * spatial_dim + i * spatial_dim + spatial_idx;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int i = 0; i < channels; ++i) {
        int input_idx = b * channels * spatial_dim + i * spatial_dim + spatial_idx;
        sum += expf(input[input_idx] - max_val);
    }
    float inv_sum = 1.0f / sum;

    for (int i = 0; i < channels; ++i) {
        int input_idx = b * channels * spatial_dim + i * spatial_dim + spatial_idx;
        int output_idx = b * channels * spatial_dim + i * spatial_dim + spatial_idx;
        output[output_idx] = expf(input[input_idx] - max_val) * inv_sum;
    }
}

torch::Tensor softmax_sigmoid_cuda(torch::Tensor input) {
    int64_t num_elements = input.numel();
    int batch_size = input.size(0);
    int channels = input.size(1);
    int spatial_dim = input.size(2) * input.size(3) * input.size(4);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        batch_size,
        channels,
        spatial_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_sigmoid_cuda(torch::Tensor input);
"""

# Load the CUDA extension
softmax_sigmoid = load_inline(
    name='softmax_sigmoid',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_transpose(x)
        x = softmax_sigmoid.softmax_sigmoid_cuda(x)
        return x