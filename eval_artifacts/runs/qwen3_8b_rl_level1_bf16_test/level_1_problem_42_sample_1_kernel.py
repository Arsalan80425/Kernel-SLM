import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool2d
source = """
#include <torch/extension.h>

__global__ void max_pool2d_kernel(const float* input, float* output, int N, int C, int H, int W, int kernel_size, int stride, int padding, int dilation, int out_H, int out_W) {
    int k = blockIdx.y;
    int l = blockIdx.x;
    int n = blockIdx.z;
    int c = threadIdx.z;

    if (n >= N || c >= C || k >= out_H || l >= out_W) return;

    int start_h = k * stride - padding;
    int start_w = l * stride - padding;

    float max_val = -INFINITY;

    for (int i = 0; i < kernel_size; ++i) {
        int input_h = start_h + i * dilation;
        for (int j = 0; j < kernel_size; ++j) {
            int input_w = start_w + j * dilation;

            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[n * C * out_H * out_W + c * out_H * out_W + k * out_W + l] = max_val;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int out_H = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int out_W = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({N, C, out_H, out_W}, input.options());

    dim3 grid(N, out_H, out_W);
    dim3 block(1, 1, C);

    max_pool2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, dilation,
        out_H, out_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool2d_ext = load_inline(
    name='max_pool2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool2d_ext.max_pool2d_cuda(x, self.maxpool.kernel_size, self.maxpool.stride, self.maxpool.padding, self.maxpool.dilation)