import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose + Min + Scale
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_kernel(
    const float* input, const float* weight, float* output,
    int N, int C, int H, int W, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int H_out, int W_out,
    float scale
) {
    int idx = blockIdx.x;
    int n = idx / (H_out * W_out);
    int spatial_idx = idx % (H_out * W_out);
    int h_out = spatial_idx / W_out;
    int w_out = spatial_idx % W_out;

    int h_start = h_out * stride_h;
    int w_start = w_out * stride_w;

    float min_val = INFINITY;
    for (int c = 0; c < C; ++c) {
        int h_end = h_start + kernel_h;
        int w_end = w_start + kernel_w;
        if (h_end > H || w_end > W) break;

        float sum = 0.0f;
        for (int i = 0; i < kernel_h; ++i) {
            for (int j = 0; j < kernel_w; ++j) {
                int h_in = h_start + i;
                int w_in = w_start + j;
                sum += input[((n * C + c) * H + h_in) * W + w_in];
            }
        }

        float conv_out = sum * weight[c * kernel_h * kernel_w];
        conv_out *= scale;
        min_val = fminf(min_val, conv_out);
    }

    output[idx] = min_val;
}

torch::Tensor fused_conv_min_cuda(
    torch::Tensor input, torch::Tensor weight,
    int kernel_h, int kernel_w, int stride_h, int stride_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_out = (H - kernel_h) / stride_h + 1;
    int W_out = (W - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, 1, H_out, W_out}, input.options());

    int total_blocks = N * H_out * W_out;
    dim3 grid(total_blocks);
    dim3 block(256);

    fused_conv_min_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, kernel_h, kernel_w,
        stride_h, stride_w, H_out, W_out,
        weight.sum().item<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_cuda(torch::Tensor input, torch::Tensor weight, int kernel_h, int kernel_w, int stride_h, int stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_cuda(
            x, self.conv.weight,
            self.conv.kernel_size[0], self.conv.kernel_size[1],
            self.conv.stride[0], self.conv.stride[1]
        )