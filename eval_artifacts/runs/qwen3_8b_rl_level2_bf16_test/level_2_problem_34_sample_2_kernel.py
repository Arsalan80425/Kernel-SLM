import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, LayerNorm, GELU, and scaling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input,
    float* output,
    const float* layer_norm_weight,
    const float* layer_norm_bias,
    float eps,
    float scaling_factor,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_D,
    int input_H,
    int input_W,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_D,
    int output_H,
    int output_W
) {
    int batch = blockIdx.x;
    if (batch >= batch_size) return;

    int idx = threadIdx.x;
    int total_elements = output_D * output_H * output_W * out_channels;
    if (idx >= total_elements) return;

    int d_out = idx / (output_H * output_W * out_channels);
    int remainder = idx % (output_H * output_W * out_channels);
    int h_out = remainder / (output_W * out_channels);
    remainder = remainder % (output_W * out_channels);
    int w_out = remainder / out_channels;
    int c_out = remainder % out_channels;

    int start_d = d_out * stride_D - padding_D;
    int start_h = h_out * stride_H - padding_H;
    int start_w = w_out * stride_W - padding_W;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < kernel_D; ++i) {
        for (int j = 0; j < kernel_H; ++j) {
            for (int k = 0; k < kernel_W; ++k) {
                int d_in = start_d + i;
                int h_in = start_h + j;
                int w_in = start_w + k;

                if (d_in >= 0 && d_in < input_D && h_in >= 0 && h_in < input_H && w_in >= 0 && w_in < input_W) {
                    int input_idx = batch * in_channels * input_D * input_H * input_W +
                                    c_out * input_D * input_H * input_W +
                                    d_in * input_H * input_W +
                                    h_in * input_W +
                                    w_in;
                    float val = input[input_idx];
                    sum += val;
                    sum_sq += val * val;
                }
            }
        }
    }

    float mean = sum / (kernel_D * kernel_H * kernel_W);
    float var = sum_sq / (kernel_D * kernel_H * kernel_W) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float normalized = (mean + layer_norm_weight[c_out] * inv_std) * layer_norm_bias[c_out];
    float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[idx] = gelu * scaling_factor;
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor layer_norm_weight,
    torch::Tensor layer_norm_bias,
    float eps,
    float scaling_factor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = layer_norm_weight.size(0);
    int input_D = input.size(2);
    int input_H = input.size(3);
    int input_W = input.size(4);

    int kernel_D = 4;
    int kernel_H = 4;
    int kernel_W = 4;
    int stride_D = 2;
    int stride_H = 2;
    int stride_W = 2;
    int padding_D = 1;
    int padding_H = 1;
    int padding_W = 1;

    int output_D = (input_D + 2 * padding_D - kernel_D) / stride_D + 1;
    int output_H = (input_H + 2 * padding_H - kernel_H) / stride_H + 1;
    int output_W = (input_W + 2 * padding_W - kernel_W) / stride_W + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_D, output_H, output_W}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = batch_size;

    conv_transpose_layer_norm_gelu_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        layer_norm_weight.data_ptr<float>(),
        layer_norm_bias.data_ptr<float>(),
        eps,
        scaling_factor,
        batch_size,
        in_channels,
        out_channels,
        input_D,
        input_H,
        input_W,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        output_D,
        output_H,
        output_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor layer_norm_weight,
    torch::Tensor layer_norm_bias,
    float eps,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.conv_transpose_layer_norm_gelu_scale_cuda(
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.layer_norm.eps,
            self.scaling_factor
        )