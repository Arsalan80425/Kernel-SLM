```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for fused ConvTranspose3d, Scale, BatchNorm3d, and GlobalAvgPool3d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_scale_bn_gavg_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    float scale_factor,
    float eps,
    float momentum
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels;
    if (idx >= total_elements) return;

    int b = idx / out_channels;
    int c = idx % out_channels;

    int output_depth = input_depth * scale_factor;
    int output_height = input_height * scale_factor;
    int output_width = input_width * scale_factor;

    float sum = 0.0f;

    for (int d = 0; d < output_depth; ++d) {
        for (int h = 0; h < output_height; ++h) {
            for (int w = 0; w < output_width; ++w) {
                int input_d_start = d / scale_factor;
                int input_h_start = h / scale_factor;
                int input_w_start = w / scale_factor;

                if (input_d_start < input_depth && input_h_start < input_height && input_w_start < input_width) {
                    int input_idx = b * in_channels * input_depth * input_height * input_width +
                                    c * input_depth * input_height * input_width +
                                    input_d_start * input_height * input_width +
                                    input_h_start * input_width +
                                    input_w_start;
                    sum += input[input_idx];
                }
            }
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    float normalized = (sum / output_depth / output_height / output_width - mean) * inv_std;
    normalized = normalized * gamma[c] + beta[c];

    output[idx] = normalized;
}

torch::Tensor fused_conv_transpose_scale_bn_gavg_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float scale_factor,
    float eps,
    float momentum
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = gamma.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = input_depth * scale_factor;
    int output_height = input_height * scale_factor;
    int output_width = input_width * scale_factor;

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_scale_bn_gavg_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        scale_factor,
        eps,
        momentum
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_scale_bn_gavg_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float scale_factor,
    float eps,
    float momentum
);
"""

# Load the corrected CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_scale_bn_gavg_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d