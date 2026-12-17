import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool use_bias,
    const float* bias
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= out_channels * input->size(0) * output_length) return;

    // Calculate output dimensions
    int n = output_idx / (out_channels * output_length);
    int c_out = (output_idx / output_length) % out_channels;
    int l_out = output_idx % output_length;

    // Calculate input dimensions
    int c_in = c_out / groups;
    int input_l_start = l_out * stride - padding;
    int input_l_end = input_l_start + kernel_size;

    float sum = 0.0f;

    // Load weight for current channel and output channel
    int weight_idx = c_in * out_channels * kernel_size + c_out * kernel_size + threadIdx.y;
    float w = weight[weight_idx];

    // Iterate through kernel positions
    for (int k = 0; k < kernel_size; ++k) {
        int input_l = input_l_start + k;
        if (input_l < 0 || input_l >= input->size(2)) continue;

        // Calculate input channel offset
        int input_c = c_in * groups + threadIdx.y;
        if (input_c >= in_channels) continue;

        // Calculate input element index
        int input_idx = n * in_channels * input->size(2) + input_c * input->size(2) + input_l;
        float val = input[input_idx];

        sum += val * w;
    }

    // Add bias if needed
    if (use_bias) sum += bias[c_out];

    // Write output
    int output_idx_final = n * out_channels * output_length + c_out * output_length + l_out;
    output[output_idx_final] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);

    int kernel_size = weight.size(2);
    int groups = in_channels / weight.size(1);
    int out_channels = weight.size(1);

    int output_length = (input_length + 2*padding - kernel_size - output_padding)/stride + 1;
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_output = out_channels * batch_size * output_length;
    int block_size = 256;
    int threads_per_block = 256;
    int num_blocks = (total_output + threads_per_block - 1) / threads_per_block;

    conv_transpose1d_kernel<<<num_blocks, threads_per_block>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        bias.defined(),
        bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding);
"""

# Load CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0]
        )