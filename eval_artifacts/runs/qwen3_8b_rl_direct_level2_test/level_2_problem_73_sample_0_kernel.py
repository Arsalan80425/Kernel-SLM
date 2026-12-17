import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + BatchNorm + Scaling
source = """
#include <torch/extension.h>

__global__ void convbn_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* scaling_factor,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int b = idx / (out_channels * height * width);
    int rem = idx % (out_channels * height * width);
    int c = rem / (height * width);
    rem = rem % (height * width);
    int h = rem / width;
    int w = rem % width;

    float sum = 0.0f;
    for (int i = -padding; i <= padding; ++i) {
        for (int j = -padding; j <= padding; ++j) {
            int input_h = h + i;
            int input_w = w + j;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = b * in_channels * height * width + c * height * width + input_h * width + input_w;
                sum += input[input_idx];
            }
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + 1e-5);
    float val = (sum - mean) * inv_std * bias[c] + running_mean[c] * bias[c] + running_mean[c] * inv_std * bias[c] * inv_std * var;

    output[idx] = val * scaling_factor[c];
}

torch::Tensor convbn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor scaling_factor,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    int total_elements = batch_size * out_channels * height * width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convbn_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scaling_factor.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convbn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor scaling_factor,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
convbn_scale = load_inline(
    name='convbn_scale',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convbn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = nn.Parameter(torch.tensor(scaling_factor))

    def forward(self, x):
        return convbn_scale.convbn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0]
        )