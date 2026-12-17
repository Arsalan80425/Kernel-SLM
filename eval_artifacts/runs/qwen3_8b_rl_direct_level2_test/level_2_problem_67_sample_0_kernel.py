import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GELU + AdaptiveAvgPool2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void gelu_adaptive_avg_pool2d_kernel(const float* input, float* output, 
                                               int B, int C, int H, int W, 
                                               int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;

    int b = idx / C;
    int c = idx % C;

    int h_start = (H - kernel_size) / 2;
    int w_start = (W - kernel_size) / 2;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_idx = b * C * H * W + c * H * W + (h_start + i) * W + (w_start + j);
            float val = input[input_idx];
            float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
            sum += gelu;
        }
    }

    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor gelu_adaptive_avg_pool2d_cuda(torch::Tensor input, int kernel_size) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({B, C}, input.options());
    int num_elements = B * C;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    gelu_adaptive_avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W, kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_adaptive_avg_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
gelu_pool = load_inline(
    name='gelu_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_adaptive_avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = gelu_pool.gelu_adaptive_avg_pool2d_cuda(x, self.conv.kernel_size[0])
        return x