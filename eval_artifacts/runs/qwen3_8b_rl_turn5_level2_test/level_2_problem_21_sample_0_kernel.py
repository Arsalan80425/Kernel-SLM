```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_bias_scale_sigmoid_kernel(
    const float* input, float* output, const float* bias, const float* scale,
    int N, int C, int H, int W, int kernel_size, int stride, int padding,
    int output_H, int output_W, int spatial_size, int C_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_H * output_W) return;

    int n = idx / (C * output_H * output_W);
    int remainder = idx % (C * output_H * output_W);
    int c = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int h_out = remainder / output_W;
    int w_out = remainder % output_W;

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = start_h + kh;
            int w_in = start_w + kw;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
                sum += input[input_idx];
            }
        }
    }

    float val = (sum + bias[c]) * scale[c];
    output[idx] = 1.0f / (1.0f + expf(-val));
}

torch::Tensor conv_bias_scale_sigmoid_cuda(
    torch::Tensor input, torch::Tensor bias, torch::Tensor scale,
    int kernel_size, int stride, int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int output_H = (H + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, output_H, output_W}, input.options());
    int total_elements = N * C * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_bias_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        N, C, H, W, kernel_size, stride, padding,
        output_H, output_W, H * W, C
    );

    return output;
}

__global__ void group_norm_kernel(
    const float* input, float* output, const float* gamma, const float* beta,
    int N, int C, int H, int W, int num_groups, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * num_groups) return;

    int n = idx / num_groups;
    int g = idx % num_groups;

    int C_per_group = C / num_groups;
    int start_c = g * C_per_group;
    int end_c = start_c + C_per_group;

    float sum = 0.0f;
    for (int c = start_c; c < end_c; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                sum += input[input_idx];
            }
        }
    }

    float mean = sum / (C_per_group * H * W);
    float sum_sq = 0.0f;
    for (int c = start_c; c < end_c; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                sum_sq += (input[input_idx] - mean) * (input[input_idx] - mean);
            }
        }
    }

    float var = sum_sq / (C_per_group * H * W);
    float inv_std = rsqrtf(var + eps);

    for (int c = start_c; c < end_c; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                int output_idx = n * num_groups * H * W + g * H * W + h * W + w;
                float val = (input[input_idx] - mean) * inv_std;
                val = val * gamma[c] + beta[c];
                output[output_idx] = val;
            }
        }
    }
}

torch::Tensor group_norm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int total_groups = N * num_groups;
    int block_size = 256;
    int grid_size = (total_groups + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_bias_scale_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale, int kernel_size, int stride, int padding);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the custom CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_bias_scale_sigmoid_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in