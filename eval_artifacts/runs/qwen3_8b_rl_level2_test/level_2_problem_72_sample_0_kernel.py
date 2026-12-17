import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D ConvTranspose, BatchNorm, and AvgPool
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_transpose_batchnorm_avgpool3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* num_batches_tracked,
    float* output,
    int input_channels,
    int output_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = output_channels * output_depth * output_height * output_width;
    if (idx >= num_elements) return;

    // Calculate output indices
    int c = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    // Calculate input indices
    int n = 0;  // Assuming batch size 1 for simplicity
    int kernel_size_3d = kernel_size * kernel_size * kernel_size;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size_3d; ++i) {
        int ki = i % kernel_size;
        int kj = (i / kernel_size) % kernel_size;
        int kk = i / (kernel_size * kernel_size);

        int input_d = d - kk;
        int input_h = h - kj;
        int input_w = w - ki;

        if (input_d >= 0 && input_d < input_depth && input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
            int input_idx = (n * input_channels + c) * input_depth * input_height * input_width +
                            input_d * input_height * input_width +
                            input_h * input_width +
                            input_w;
            sum += input[input_idx];
        }
    }

    // Apply weight, bias, batchnorm, and pooling
    sum /= kernel_size_3d;
    float inv_std = 1.0f / sqrtf(running_var[c] + eps);
    float normalized = (sum - running_mean[c]) * inv_std;
    output[idx] = normalized * weight[c] + bias[c];
}

torch::Tensor fused_conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    int kernel_size,
    int stride,
    int padding
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_size_3d = kernel_size * kernel_size * kernel_size;
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({1, output_channels, output_depth, output_height, output_width}, input.options());

    int num_elements = output_channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_transpose_batchnorm_avgpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        num_batches_tracked.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_batchnorm_avgpool3d_cuda'],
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
        return fused_ops.fused_conv_transpose_batchnorm_avgpool3d_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.num_batches_tracked,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )