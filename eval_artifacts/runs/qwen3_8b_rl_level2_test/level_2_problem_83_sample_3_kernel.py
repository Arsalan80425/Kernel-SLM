import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + min + clamp + dropout
source = """
#include <torch/extension.h>

__global__ void fused_conv_norm_min_clamp_dropout_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    float min_value,
    float max_value,
    float dropout_p,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int input_d,
    int input_h,
    int input_w,
    int output_d,
    int output_h,
    int output_w,
    int channels,
    int groups,
    int total_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    int batch = idx / (groups * channels * output_d * output_h * output_w);
    int remainder = idx % (groups * channels * output_d * output_h * output_w);
    int group = remainder / (channels * output_d * output_h * output_w);
    remainder = remainder % (channels * output_d * output_h * output_w);
    int channel = remainder / (output_d * output_h * output_w);
    remainder = remainder % (output_d * output_h * output_w);
    int d = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int h = remainder / output_w;
    int w = remainder % output_w;

    int input_start_d = d * stride_d;
    int input_start_h = h * stride_h;
    int input_start_w = w * stride_w;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kd = 0; kd < kernel_size_d; ++kd) {
        int id = input_start_d + kd;
        if (id < input_d) {
            for (int kh = 0; kh < kernel_size_h; ++kh) {
                int ih = input_start_h + kh;
                if (ih < input_h) {
                    for (int kw = 0; kw < kernel_size_w; ++kw) {
                        int iw = input_start_w + kw;
                        if (iw < input_w) {
                            int input_idx = batch * in_channels * input_d * input_h * input_w +
                                            (group * channels + channel) * input_d * input_h * input_w +
                                            id * input_h * input_w +
                                            ih * input_w +
                                            iw;
                            float val = input[input_idx];
                            sum += val;
                            sum_sq += val * val;
                        }
                    }
                }
            }
        }
    }

    float mean = sum / (kernel_size_d * kernel_size_h * kernel_size_w);
    float var = sum_sq / (kernel_size_d * kernel_size_h * kernel_size_w) - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    float weight_idx = (group * channels + channel) * kernel_size_d * kernel_size_h * kernel_size_w;
    float val = (sum * inv_std) * gamma[weight_idx] + beta[weight_idx] + bias[channel];

    val = fminf(val, min_value);
    val = fmaxf(val, max_value);

    if (dropout_p > 0.0f) {
        float keep_prob = 1.0f - dropout_p;
        val = (curand_uniform(&prng) < keep_prob) ? val / keep_prob : 0.0f;
    }

    int output_idx = batch * groups * channels * output_d * output_h * output_w +
                     group * channels * output_d * output_h * output_w +
                     channel * output_d * output_h * output_w +
                     d * output_h * output_w +
                     h * output_w +
                     w;
    output[output_idx] = val;
}

torch::Tensor fused_conv_norm_min_clamp_dropout_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    float min_value,
    float max_value,
    float dropout_p,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w
) {
    int in_channels = input.size(1);
    int groups = in_channels / gamma.size(0);
    int channels_per_group = in_channels / groups;

    int batch_size = input.size(0);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int output_d = (input_d - kernel_size_d) / stride_d + 1;
    int output_h = (input_h - kernel_size_h) / stride_h + 1;
    int output_w = (input_w - kernel_size_w) / stride_w + 1;

    int total_output_elements = batch_size * groups * channels_per_group * output_d * output_h * output_w;

    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;

    fused_conv_norm_min_clamp_dropout_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        min_value,
        max_value,
        dropout_p,
        kernel_size_d,
        kernel_size_h,
        kernel_size_w,
        stride_d,
        stride_h,
        stride_w,
        input_d,
        input_h,
        input_w,
        output_d,
        output_h,
        output_w,
        in_channels,
        groups,
        total_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_norm_min_clamp_dropout_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    float min_value,
    float max_value,
    float dropout_p,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_norm_min_clamp_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        return fused_ops.fused_conv_norm_min_clamp_dropout_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.norm.weight,
            self.norm.bias,
            self.min_value,
            self.max_value,
            self.dropout.p,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2]
        )