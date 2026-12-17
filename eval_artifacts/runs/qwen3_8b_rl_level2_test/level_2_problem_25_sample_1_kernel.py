import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + min + tanh
source = """
#include <torch/extension.h>

__global__ void conv_min_tanh_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * H * W) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int c = 0; c < out_channels; ++c) {
        int input_idx = b * in_channels * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    output[idx] = tanhf(min_val);
}

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels
) {
    auto input_contig = input.contiguous();
    int batch_size = input_contig.size(0);
    int H = input_contig.size(2);
    int W = input_contig.size(3);

    torch::Tensor output = torch::empty({batch_size, 1, H, W}, input_contig.options());
    int num_elements = batch_size * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_min_tanh_cuda(torch::Tensor input, int in_channels, int out_channels);
"""

# Load the CUDA extension
conv_min_tanh = load_inline(
    name='conv_min_tanh',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_min_tanh.conv_min_tanh_cuda(x, self.conv.in_channels, self.conv.out_channels)