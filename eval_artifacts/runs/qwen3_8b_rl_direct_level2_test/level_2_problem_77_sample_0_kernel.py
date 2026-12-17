import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, BatchNorm3d, and GlobalAvgPool3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_batchnorm_avgpool3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float eps,
    float scale_factor,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int input_d = idx * input_depth * input_height * input_width;
    int input_h = idx * input_height * input_width;
    int input_w = idx * input_width;

    float sum = 0.0f;

    for (int out_d = 0; out_d < kernel_size; ++out_d) {
        int input_d_start = input_d + out_d;
        if (input_d_start >= input_depth) break;

        for (int out_h = 0; out_h < kernel_size; ++out_h) {
            int input_h_start = input_h + out_h;
            if (input_h_start >= input_height) break;

            for (int out_w = 0; out_w < kernel_size; ++out_w) {
                int input_w_start = input_w + out_w;
                if (input_w_start >= input_width) break;

                int input_idx = input_d_start * input_height * input_width + input_h_start * input_width + input_w_start;
                int weight_idx = out_d * kernel_size * kernel_size * in_channels + out_h * kernel_size + out_w;

                float val = input[input_idx] * weight[weight_idx];
                val += bias[weight_idx];
                val = val * gamma[weight_idx] + beta[weight_idx];
                val = val / sqrtf(running_var[weight_idx] + eps);

                sum += val;
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_size = weight.size(2);
    int stride = kernel_size;
    int padding = 0;

    int output_depth = (input_depth - 1) * stride + kernel_size;
    int output_height = (input_height - 1) * stride + kernel_size;
    int output_width = (input_width - 1) * stride + kernel_size;

    auto output = torch::empty({batch_size, out_channels, 1, 1, 1}, input.options());

    int total_elements = batch_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_batchnorm_avgpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        scale_factor,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float scale_factor
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_avgpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        return conv_ext.conv_transpose_batchnorm_avgpool3d_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.eps,
            self.scale_factor
        )