import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose1d CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int kernel_size,
    int stride,
    int dilation,
    bool bias_enabled,
    const float* bias,
    int output_length
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= batch_size * out_channels * output_length) return;

    int b = output_idx / (out_channels * output_length);
    int c_out = (output_idx / output_length) % out_channels;
    int l_out = output_idx % output_length;

    int start_l_in = l_out * stride - (kernel_size - 1) * dilation;
    int end_l_in = start_l_in + kernel_size * dilation;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int start_l_in_c = start_l_in + c_in * dilation;
        for (int k = 0; k < kernel_size; ++k) {
            int l_in = start_l_in_c + k * dilation;
            if (l_in >= 0 && l_in < input_length) {
                int input_idx = b * in_channels * input_length + c_in * input_length + l_in;
                int weight_idx = c_out * in_channels * kernel_size + c_in * kernel_size + k;
                float val = input[input_idx] * weight[weight_idx];
                sum += val;
            }
        }
    }

    if (bias_enabled) {
        sum += bias[c_out];
    }

    int output_idx_final = b * out_channels * output_length + c_out * output_length + l_out;
    output[output_idx_final] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int dilation,
    bool bias_enabled,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int output_length = (input_length - 1) * stride + kernel_size - dilation;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        kernel_size,
        stride,
        dilation,
        bias_enabled,
        bias_enabled ? bias.const_data_ptr<float>() : nullptr,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation, bool bias_enabled, torch::Tensor bias);
"""

# Load the CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.stride[0],
            self.conv1d.dilation[0],
            self.conv1d.bias is not None,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )