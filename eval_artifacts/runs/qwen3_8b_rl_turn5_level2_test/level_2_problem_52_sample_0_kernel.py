import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused activation, conv, and batchnorm
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float sp = log1pf(expf(x));
        float tanh_sp = tanhf(sp);
        output[idx] = x * tanh_sp;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void conv_bn_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    int batch_size,
    int channels_in,
    int channels_out,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels_out * height_in * width_in) return;

    int n = idx / (channels_out * height_in * width_in);
    int c_out = (idx / (height_in * width_in)) % channels_out;
    int h_out = (idx / width_in) % height_in;
    int w_out = idx % width_in;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_out * stride + kh - padding;
            int w_in = w_out * stride + kw - padding;
            if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                int c_in = c_out;
                int input_idx = n * channels_in * height_in * width_in + c_in * height_in * width_in + h_in * width_in + w_in;
                sum += input[input_idx];
            }
        }
    }

    float mean = running_mean[c_out];
    float var = running_var[c_out];
    float inv_std = rsqrtf(var + eps);
    float val = (sum - mean) * inv_std * weight[c_out * channels_in] + bias[c_out];
    output[idx] = val;
}

torch::Tensor conv_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int channels_out = weight.size(0);
    int height_out = input.size(2) / stride;
    int width_out = input.size(3) / stride;
    auto output = torch::empty({batch_size, channels_out, height_out, width_out}, input.options());

    int num_elements = batch_size * channels_out * height_out * width_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_bn_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        batch_size,
        input.size(1),
        channels_out,
        input.size(2),
        input.size(3),
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input);
torch::Tensor conv_bn_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda', 'conv_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        x = fused_ops.fused_activation_cuda(x)
        return fused_ops.conv_bn_cuda(
            x,
            self.conv.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            1  # Assuming dilation is 1 as default
        )