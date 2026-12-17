import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for transposed 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int output_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_length;
    if (idx >= total_elements) return;

    // Calculate batch, output channel, and output position
    int b = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int oc = remaining / output_length;
    int l_out = remaining % output_length;

    // Calculate input channel and kernel offset
    int ic = threadIdx.x % in_channels;
    int k = threadIdx.x / in_channels;

    // Calculate input start position
    int l_in_start = l_out * stride - (k * dilation + padding);
    int l_in_end = l_in_start + (dilation * (kernel_size - 1) + 1);

    // Apply padding
    l_in_start = max(l_in_start, 0);
    l_in_end = min(l_in_end, input_length);

    // Compute sum of valid kernel elements
    float sum = 0.0f;
    for (int l_in = l_in_start; l_in < l_in_end; l_in++) {
        int valid_k = (l_in - l_in_start) / dilation;
        if (valid_k >= 0 && valid_k < kernel_size) {
            int weight_idx = oc * in_channels * kernel_size + ic * kernel_size + valid_k;
            float val = input[b * in_channels * input_length + ic * input_length + l_in];
            sum += val * weight[weight_idx];
        }
    }

    // Apply bias if present
    float out_val = sum;
    if (bias) {
        out_val += bias[oc];
    }

    // Write to output
    int output_idx = b * out_channels * output_length + oc * output_length + l_out;
    output[output_idx] = out_val;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    
    // Calculate output length
    int output_length = (input_length - 1) * stride + dilation * (kernel_size - 1) + 1;
    int out_channels = weight.size(0);

    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    // Calculate grid and block
    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Launch kernel
    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        output_length,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
conv_transpose1d_extension = load_inline(
    name='conv_transpose1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d_extension.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )