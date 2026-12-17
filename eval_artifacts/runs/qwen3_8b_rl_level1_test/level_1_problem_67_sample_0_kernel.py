import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D Convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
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
    int groups,
    bool has_bias,
    const float* bias,
    int L_in,
    int L_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * L_out) return;

    // Calculate batch, output_channel, and spatial position
    int b = idx / (out_channels * L_out);
    int remainder = idx % (out_channels * L_out);
    int oc = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input spatial start position
    int l_in_start = l_out * stride - padding;
    if (l_in_start < 0) l_in_start = 0;

    // Calculate sum over input channels and kernel positions
    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int in_c_start = g * in_channels / groups;
        int out_c_start = g * out_channels / groups;

        for (int i = 0; i < kernel_size; ++i) {
            int l_in = l_in_start + i * dilation;
            if (l_in >= L_in) break;

            for (int c = 0; c < in_channels / groups; ++c) {
                int in_c = in_c_start + c;
                int weight_idx = (oc / groups) * in_channels + in_c;
                float w = weight[weight_idx];
                float x = input[b * in_channels * L_in + in_c * L_in + l_in];
                sum += x * w;
            }
        }
    }

    // Apply bias if present
    if (has_bias) sum += bias[oc];

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch, channels, length)");
    TORCH_CHECK(weight.dim() == 3, "Weight must be 3D (out_channels, in_channels/groups, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels)");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int L_in = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int groups = weight.size(1) * in_channels / out_channels;

    int L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, L_out}, input.options());

    int num_elements = batch_size * out_channels * L_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        L_in,
        L_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_extension.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0),
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.dilation[0],
            self.conv1d.groups
        )