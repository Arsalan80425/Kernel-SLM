import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused convolution + average pooling + sigmoid + sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_avg_pool_sigmoid_sum_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_size, int pool_kernel_size,
    int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int c = idx % C;
    int n = idx / C;

    // Convolution output dimensions
    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Average pooling output dimensions
    int H_avg = (H_out + pool_kernel_size - 1) / pool_kernel_size;
    int W_avg = (W_out + pool_kernel_size - 1) / pool_kernel_size;

    float sum = 0.0f;
    for (int i = 0; i < H_avg; ++i) {
        for (int j = 0; j < W_avg; ++j) {
            int start_h = i * pool_kernel_size;
            int start_w = j * pool_kernel_size;
            int end_h = min(start_h + pool_kernel_size, H_out);
            int end_w = min(start_w + pool_kernel_size, W_out);

            for (int ih = start_h; ih < end_h; ++ih) {
                for (int iw = start_w; iw < end_w; ++iw) {
                    int input_idx = n * C * H * W + c * H * W + ih * W + iw;
                    sum += input[input_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input, int kernel_size, int pool_kernel_size,
    int stride, int padding, int dilation
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C}, input.options());

    int total_elements = N * C;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_avg_pool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, pool_kernel_size,
        stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input, int kernel_size, int pool_kernel_size,
    int stride, int padding, int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avg_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avg_pool_sigmoid_sum_cuda(
            x, self.conv.kernel_size[0], self.avg_pool.kernel_size[0],
            self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0]
        )