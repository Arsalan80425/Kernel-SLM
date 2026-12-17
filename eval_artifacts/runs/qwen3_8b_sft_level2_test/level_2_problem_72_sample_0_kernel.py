import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + BatchNorm3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_batchnorm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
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
    int stride,
    int padding,
    float eps,
    float momentum,
    bool training
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * input_depth * input_height * input_width) return;

    // Decompose 1D index to 5D output indices
    int total_elements = batch_size * out_channels * input_depth * input_height * input_width;
    int n = idx / (out_channels * input_depth * input_height * input_width);
    int remainder = idx % (out_channels * input_depth * input_height * input_width);
    int c = remainder / (input_depth * input_height * input_width);
    remainder %= (input_depth * input_height * input_width);
    int d = remainder / (input_height * input_width);
    remainder %= (input_height * input_width);
    int h = remainder / input_width;
    int w = remainder % input_width;

    float sum = 0.0f;

    // Calculate input indices for each weight element
    for (int i = 0; i < kernel_size; ++i) {
        int id = d + i - padding;
        for (int j = 0; j < kernel_size; ++j) {
            int ih = h + j - padding;
            for (int k = 0; k < kernel_size; ++k) {
                int iw = w + k - padding;
                if (id >= 0 && id < input_depth && ih >= 0 && ih < input_height && iw >= 0 && iw < input_width) {
                    int input_idx = n * in_channels * input_depth * input_height * input_width
                                 + c * input_depth * input_height * input_width
                                 + id * input_height * input_width
                                 + ih * input_width
                                 + iw;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Apply batchnorm
    float inv_std = 1.0f / sqrtf(running_var[c] + eps);
    float normalized = sum * inv_std;
    float transformed = normalized * weight[c] + bias[c];

    // Update running stats if training
    if (training) {
        float delta = normalized - running_mean[c];
        atomicAdd(&running_mean[c], momentum * delta);
        atomicAdd(&running_var[c], momentum * delta * delta);
    }

    output[idx] = transformed;
}

torch::Tensor fused_conv_transpose_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    int kernel_size,
    int stride,
    int padding,
    float eps,
    float momentum,
    bool training
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int out_channels = weight.size(0);
    int kernel = kernel_size;

    auto output = torch::empty({batch_size, out_channels, input_depth, input_height, input_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_batchnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel,
        stride,
        padding,
        eps,
        momentum,
        training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    int kernel_size,
    int stride,
    int padding,
    float eps,
    float momentum,
    bool training
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_batchnorm_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_batchnorm_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.batch_norm.eps,
            self.batch_norm.momentum,
            self.training
        )