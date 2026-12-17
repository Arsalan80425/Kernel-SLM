import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GELU + AdaptiveAvgPool2d
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void gelu_avgpool_kernel(const float* input, float* output, int B, int C, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = B * C;
    if (idx >= total_elements) return;

    const int b = idx / C;
    const int c = idx % C;

    float sum = 0.0f;
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            const int input_idx = b * C * H * W + c * H * W + h * W + w;
            const float val = input[input_idx];
            const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
            sum += gelu;
        }
    }
    output[idx] = sum / (H * W);
}

torch::Tensor gelu_avgpool_cuda(torch::Tensor input) {
    const int B = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    torch::Tensor output = torch::empty({B, C}, input.options());
    const int num_elements = B * C;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_avgpool_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), B, C, H, W);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_avgpool_cuda(torch::Tensor input);
"""

# Load the CUDA extension
gelu_avgpool_ext = load_inline(
    name='gelu_avgpool_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_avgpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = gelu_avgpool_ext.gelu_avgpool_cuda(x)
        return x