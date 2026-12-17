import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_instance_norm_clamp_max_kernel(
    const float* input,
    const float* multiplier,
    const float* gamma,
    const float* beta,
    float* output,
    int N,
    int H_out,
    int W_out,
    int C,
    int D_in,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    float clamp_min,
    float clamp_max,
    int D_out,
    int H_in,
    int W_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H_out * W_out) return;

    int n = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h_out = hw / W_out;
    int w_out = hw % W_out;

    int d_out = idx / (N * H_out * W_out) % D_out;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int d_in = d_out * stride_d - pad_d; d_in < d_out * stride_d + kernel_d - pad_d; ++d_in) {
        for (int h_in = h_out * stride_h - pad_h; h_in < h_out * stride_h + kernel_h - pad_h; ++h_in) {
            for (int w_in = w_out * stride_w - pad_w; w_in < w_out * stride_w + kernel_w - pad_w; ++w_in) {
                int input_idx = n * C * D_in * H_in * W_in +
                                (d_in - pad_d) * C * H_in * W_in +
                                (h_in - pad_h) * C * W_in +
                                (w_in - pad_w) * C +
                                (d_in - pad_d) * C * H_in * W_in +
                                (h_in - pad_h) * C * W_in +
                                (w_in - pad_w) * C +
                                (d_in - pad_d) * C * H_in * W_in +
                                (h_in - pad_h) * C * W_in +
                                (w_in - pad_w) * C;
                float val = input[input_idx] * multiplier[d_in - pad_d];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float var = sum_sq / (kernel_d * kernel_h * kernel_w) - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    float normalized = (sum - mean) * inv_std;
    normalized = clampf(normalized, clamp_min, clamp_max);
    normalized *= multiplier[d_out];

    int output_idx = n * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = normalized;
}

torch::Tensor fused_conv_instance_norm_clamp_max_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    torch::Tensor gamma,
    torch::Tensor beta,
    float clamp_min,
    float clamp_max
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_d = multiplier.size(2);
    int kernel_h = multiplier.size(3);
    int kernel_w = multiplier.size(4);

    int stride_d = 1;
    int stride_h = 1;
    int stride_w = 1;
    int pad_d = 0;
    int pad_h = 0;
    int pad_w = 0;

    int D_out = (D_in - kernel_d + 2 * pad_d) / stride_d + 1;
    int H_out = (H_in - kernel_h + 2 * pad_h) / stride_h + 1;
    int W_out = (W_in - kernel_w + 2 * pad_w) / stride_w + 1;

    auto output = torch::empty({N, 1, H_out, W_out}, input.options());

    int total_threads = N * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    fused_conv_instance_norm_clamp_max_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        multiplier.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        H_out,
        W_out,
        C,
        D_in,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        pad_d,
        pad_h,
        pad_w,
        clamp_min,
        clamp_max,
        D_out,
        H_in,
        W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_instance_norm_clamp_max_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    torch::Tensor gamma,
    torch::Tensor beta,
    float clamp_min,
    float clamp_max
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_instance_norm_clamp_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_conv_instance_norm_clamp_max_cuda(
            x,
            self.multiplier,
            self.instance_norm.weight,
            self.instance_norm.bias,
            self.clamp_min,
            self.clamp_max
        )