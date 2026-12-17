import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise + pointwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* pointwise_bias,
    float* output,
    int batch_size,
    int in_channels,
    int input_h,
    int input_w,
    int out_h,
    int out_w,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups,
    bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * groups * out_h * out_w;
    if (idx >= total_elements) return;

    // Decompose index into n, g, i, j
    int n = idx / (groups * out_h * out_w);
    int remaining = idx % (groups * out_h * out_w);
    int g = remaining / (out_h * out_w);
    remaining %= (out_h * out_w);
    int i = remaining / out_w;
    int j = remaining % out_w;

    int c = g * in_channels / groups;  // Each group has in_channels / groups channels

    float sum = 0.0f;
    for (int di = 0; di < kernel_size; ++di) {
        for (int dj = 0; dj < kernel_size; ++dj) {
            int input_i = i + di * dilation - padding;
            int input_j = j + dj * dilation - padding;
            if (input_i >= 0 && input_i < input_h && input_j >= 0 && input_j < input_w) {
                int input_idx = n * in_channels * input_h * input_w + g * in_channels / groups * input_h * input_w + c * input_h * input_w + input_i * input_w + input_j;
                sum += input[input_idx] * depthwise_weights[g * in_channels * kernel_size * kernel_size + c * kernel_size * kernel_size + di * kernel_size + dj];
            }
        }
    }

    if (has_bias) {
        sum += pointwise_bias[g];
    }

    int output_idx = n * groups * out_h * out_w + g * out_h * out_w + i * out_w + j;
    output[output_idx] = sum * pointwise_weights[g];
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(depthwise_weights.dim() == 4, "Depthwise weights must be 4D");
    TORCH_CHECK(pointwise_weights.dim() == 2, "Pointwise weights must be 2D");
    TORCH_CHECK((pointwise_bias.dim() == 0 || pointwise_bias.dim() == 1), "Pointwise bias must be 0 or 1D");
    TORCH_CHECK(pointwise_weights.size(0) == depthwise_weights.size(0), "Channel mismatch");
    TORCH_CHECK(pointwise_weights.size(1) == depthwise_weights.size(1), "Height/Width mismatch");
    TORCH_CHECK(pointwise_weights.size(0) == pointwise_bias.size(0), "Bias size mismatch");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_h = (input_h + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int out_w = (input_w + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, pointwise_weights.size(0), out_h, out_w}, input.options());

    int total_elements = batch_size * groups * out_h * out_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        input_h,
        input_w,
        out_h,
        out_w,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        pointwise_bias.defined()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
);
"""

# Load CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv2d_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.pointwise.bias if self.pointwise.bias else torch.empty(0),
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0],
            self.depthwise.groups
        )