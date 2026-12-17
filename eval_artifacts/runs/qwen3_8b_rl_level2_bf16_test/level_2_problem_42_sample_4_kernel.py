import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float *input, const float *bias, float *output,
    int batch_size, int out_channels, int H, int W,
    int kernel_size, int stride, int padding, int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int C = out_channels;
    int H_out = H;
    int W_out = W;

    for (int c = threadIdx.y; c < C; c += blockDim.y) {
        float sum = 0.0f;
        for (int i = 0; i < kernel_size * kernel_size; ++i) {
            int h = idx * stride + (i / kernel_size) * stride + padding;
            int w = (i % kernel_size) * stride + padding;
            sum += input[idx * C * H * W + c * H * W + h * W + w];
        }
        float avg = sum / (kernel_size * kernel_size);
        float log_sum = avg + bias[c];
        log_sum = logf(sumexpf(log_sum, log_sum));
        output[idx * C + c] = log_sum;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
) {
    int batch_size = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H - kernel_size + 2 * padding + output_padding) / stride + 1;
    int W_out = (W - kernel_size + 2 * padding + output_padding) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, C}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, {block_size, C}>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, C, H, W,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )