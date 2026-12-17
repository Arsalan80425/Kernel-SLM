import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for depthwise and pointwise convolutions
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int height_in,
    int width_in,
    int height_out,
    int width_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * in_channels * height_out * width_out) return;

    int n = index / (in_channels * height_out * width_out);
    int remaining = index % (in_channels * height_out * width_out);
    int c = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int dh = 0; dh < kernel_size; ++dh) {
        for (int dw = 0; dw < kernel_size; ++dw) {
            int h_in = h_in_start + dh * dilation;
            int w_in = w_in_start + dw * dilation;
            if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                int input_idx = n * in_channels * height_in * width_in +
                               c * height_in * width_in +
                               h_in * width_in +
                               w_in;
                sum += input[input_idx] * weight[c * kernel_size * kernel_size + dh * kernel_size + dw];
            }
        }
    }
    output[index] = sum;
}

__global__ void pointwise_conv_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_out,
    int width_out,
    bool has_bias,
    const float* bias
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * height_out * width_out) return;

    int n = index / (out_channels * height_out * width_out);
    int remaining = index % (out_channels * height_out * width_out);
    int c_out = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    float val = input[index];
    if (has_bias) val += bias[c_out];
    int weight_idx = c_out * in_channels;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        val += input[index] * weight[weight_idx + c_in];
    }
    output[index] = val;
}

torch::Tensor depthwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(weight.size(2) == 1 && weight.size(3) == 1, "Weight must be 1x1");
    TORCH_CHECK(weight.size(1) == input.size(1), "Input and weight channels must match");
    TORCH_CHECK(weight.size(0) == input.size(1), "Input and weight channels must match");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int kernel_size = weight.size(2);
    int height_out = (height_in + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int width_out = (width_in + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * in_channels * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        height_in,
        width_in,
        height_out,
        width_out
    );

    return output;
}

torch::Tensor pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    bool has_bias,
    torch::Tensor bias
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(weight.size(0) == input.size(1), "Input and weight channels must match");
    TORCH_CHECK(weight.size(1) == input.size(2) * input.size(3), "Weight size mismatch");
    TORCH_CHECK((!has_bias || (bias.dim() == 1 && bias.size(0) == weight.size(1))), "Bias size mismatch");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_out = input.size(2);
    int width_out = input.size(3);
    int out_channels = weight.size(1);

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_out,
        width_out,
        has_bias,
        bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv_cuda = load_inline(
    name='conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda', 'pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = conv_cuda.depthwise_conv_cuda(x, self.depthwise.weight, self.depthwise.stride[0], self.depthwise.padding[0], self.depthwise.dilation[0])
        if self.pointwise.bias is not None:
            return conv_cuda.pointwise_conv_cuda(x, self.pointwise.weight, True, self.pointwise.bias)
        else:
            return conv_cuda.pointwise_conv_cuda(x, self.pointwise.weight, False, torch.tensor([]))