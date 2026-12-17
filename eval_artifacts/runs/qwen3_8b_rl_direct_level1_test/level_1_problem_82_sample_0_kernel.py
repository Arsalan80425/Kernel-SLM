import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution with bias
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int input_h,
    int input_w,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * input_h * input_w) return;

    int n = idx / (in_channels * input_h * input_w);
    int c = (idx / (input_h * input_w)) % in_channels;
    int h = (idx / input_w) % input_h;
    int w = idx % input_w;

    int start_h = h * stride - padding;
    int start_w = w * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw;
            if (w_in < 0 || w_in >= input_w) continue;
            sum += input[n * in_channels * input_h * input_w + c * input_h * input_w + h_in * input_w + w_in];
        }
    }

    sum /= (kernel_size * kernel_size);
    if (bias) sum += bias[c];
    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (channels, 1, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (channels,)");
    TORCH_CHECK(weight.size(0) == input.size(1), "In_channels mismatch");
    TORCH_CHECK(weight.size(2) == kernel_size, "Kernel size mismatch");
    TORCH_CHECK(weight.size(3) == kernel_size, "Kernel size mismatch");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * in_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        input_h,
        input_w,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device)
        return depthwise_conv2d.depthwise_conv2d_cuda(x, weight, bias, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0])