import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise Conv2d
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(const float* input, const float* weights, const float* bias, float* output,
                                      int batch_size, int in_channels, int height_in, int width_in,
                                      int kernel_size, int stride, int padding) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * in_channels * height_in * width_in) return;

    int n = index / (in_channels * height_in * width_in);
    int c_in = (index / (height_in * width_in)) % in_channels;
    int h_in = (index / width_in) % height_in;
    int w_in = index % width_in;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int h_start = h_in - padding + k;
        int w_start = w_in - padding + k;
        if (h_start >= 0 && h_start < height_in && w_start >= 0 && w_start < width_in) {
            sum += input[((n * in_channels + c_in) * height_in + h_start) * width_in + w_start] * weights[k];
        }
    }
    sum += bias[c_in];
    output[index] = sum;
}

torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias,
                                  int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (NCHW)");
    TORCH_CHECK(weights.dim() == 1, "Weights must be 1D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weights.size(0) == kernel_size, "Weights size mismatch");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias size mismatch");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int height_out = (height_in + 2 * padding - kernel_size) / stride + 1;
    int width_out = (width_in + 2 * padding - kernel_size) / stride + 1;
    auto output = torch::empty({batch_size, in_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * in_channels * height_in * width_in;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weights.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, height_in, width_in,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias,
                                  int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv.depthwise_conv_cuda(
            x,
            torch.randn(self.kernel_size, device=x.device, dtype=x.dtype),
            torch.randn(self.in_channels, device=x.device, dtype=x.dtype),
            self.kernel_size,
            self.stride,
            self.padding
        )