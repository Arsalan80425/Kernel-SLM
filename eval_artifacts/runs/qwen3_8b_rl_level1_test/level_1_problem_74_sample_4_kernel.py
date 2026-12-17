import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int L_in,
    int C_out,
    int L_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * L_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input channel and spatial position
    int c_in = c_out / groups;
    int c_out_group = c_out % groups;
    int l_in_start = (l_out - kernel_size + dilation * (kernel_size - 1) - 2 * padding) / stride;

    // Check if within bounds
    if (l_in_start < 0 || l_in_start >= L_in) return;

    // Calculate input spatial positions with dilation
    for (int i = 0; i < kernel_size; ++i) {
        int l_in = l_in_start + i * dilation;
        if (l_in < 0 || l_in >= L_in) break;

        // Calculate weight indices
        int weight_c_in = c_in;
        int weight_c_out = c_out_group;
        int weight_l_in = l_in;
        int weight_idx = (weight_c_in * C_out + weight_c_out) * L_in * kernel_size + weight_l_in * kernel_size + i;
        float weight_val = weight[weight_idx];

        // Calculate input value
        int input_idx = n * C_in * L_in + weight_c_in * L_in + l_in;
        float input_val = input[input_idx];

        // Apply weight and bias
        float val = input_val * weight_val;
        if (bias) val += bias[c_out_group];

        // Write to output
        int output_idx = n * C_out * L_out + c_out * L_out + l_out;
        output[output_idx] += val;
    }
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(0) == bias.size(0), "Weight and bias channels mismatch");
    TORCH_CHECK(weight.size(3) == input.size(1), "Input channels mismatch");
    TORCH_CHECK(weight.size(2) == input.size(2), "Input length mismatch");

    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(1);
    int L_out = (L_in - 1) * stride + weight.size(2) - 2 * padding + dilation * (weight.size(2) - 1) + 1;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, L_in, C_out, L_out,
        weight.size(2), stride, padding, dilation, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation, int groups);
"""

# Load CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([]),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0],
            self.conv1d_transpose.groups
        )