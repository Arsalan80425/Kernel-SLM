import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GELU + GroupNorm after ConvTranspose
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_gelu_groupnorm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int N, int C, int H, int W,
    int G, int C_per_G,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H * W) return;

    // Calculate output dimensions
    int H_out = (H - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W - 1) * stride + kernel_size - 2 * padding + output_padding;
    int total_elements = N * G * H_out * W_out;

    // Calculate output indices
    int n = idx / (G * H_out * W_out);
    int remainder = idx % (G * H_out * W_out);
    int g = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int h_in = (h_out - kernel_size + 2 * padding - output_padding) / stride;
    int w_in = (w_out - kernel_size + 2 * padding - output_padding) / stride;
    if (h_in < 0 || w_in < 0) return;

    // Compute GELU
    float x = input[((n * C + g * C_per_G) * H + h_in) * W + w_in];
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    // GroupNorm computation
    int group_start = g * C_per_G;
    int group_end = group_start + C_per_G;
    int h_in_clamped = min(max(h_in, 0), H-1);
    int w_in_clamped = min(max(w_in, 0), W-1);
    int input_idx = ((n * C + group_start) * H + h_in_clamped) * W + w_in_clamped;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < C_per_G; ++i) {
        sum += input[input_idx];
        sum_sq += input[input_idx];
        input_idx += H * W;
    }

    float mean = sum / C_per_G;
    float var = sum_sq / C_per_G - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Apply GELU and normalization
    float normalized = (gelu - mean) * inv_std;
    output[idx] = normalized * gamma[g] + beta[g];
}

torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
) {
    auto input_contig = input.contiguous();
    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);
    int G = gamma.size(0);
    int C_per_G = C / G;

    // Calculate output dimensions
    int H_out = (H - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W - 1) * stride + kernel_size - 2 * padding + output_padding;

    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input_contig.options());

    int total_elements = N * G * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gelu_groupnorm_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W,
        G, C_per_G,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return fused_ops.fused_gelu_groupnorm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.dilation
        )