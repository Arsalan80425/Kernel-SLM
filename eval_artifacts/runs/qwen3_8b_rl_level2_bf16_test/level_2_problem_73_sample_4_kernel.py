import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv+BN+Scale
source = """
#include <torch/extension.h>

__global__ void convbn_scale_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float scaling_factor,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int output_h, int output_w,
    int weight_h, int weight_w,
    int C_input, int H_input, int W_input
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * output_h * output_w;
    if (idx >= total_elements) return;

    // Compute (n, c, oh, ow)
    int n = idx / (C * output_h * output_w);
    int remainder = idx % (C * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    // Compute (h_start, w_start) in input
    int h_start = oh * stride_h - padding_h;
    int w_start = ow * stride_w - padding_w;

    // Compute sum over spatial window
    float sum = 0.0f;
    for (int h = 0; h < kernel_h; ++h) {
        int h_in = h_start + h * dilation_h;
        if (h_in < 0 || h_in >= H_input) continue;
        for (int w = 0; w < kernel_w; ++w) {
            int w_in = w_start + w * dilation_w;
            if (w_in < 0 || w_in >= W_input) continue;
            sum += input[n * C_input * H_input * W_input +
                         c * H_input * W_input +
                         h_in * W_input +
                         w_in];
        }
    }

    // Compute BN and scale
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + 1e-5);
    float x = (sum - mean) * inv_std;
    x = x * gamma[c] + beta[c];
    x *= scaling_factor;

    // Write output
    output[n * C * output_h * output_w +
          c * output_h * output_w +
          oh * output_w +
          ow] = x;
}

torch::Tensor convbn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_input = input.size(2);
    int W_input = input.size(3);

    int kernel_size = kernel_h * kernel_w;
    int output_h = (H_input + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (W_input + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convbn_scale_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        running_mean.contiguous().data_ptr<float>(),
        running_var.contiguous().data_ptr<float>(),
        gamma.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C, output_h, output_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        output_h, output_w,
        kernel_h, kernel_w,
        C, H_input, W_input
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convbn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
);
"""

# Load CUDA extension
convbn_scale = load_inline(
    name='convbn_scale',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convbn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return convbn_scale.convbn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.weight,
            self.bn.bias,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1]
        )