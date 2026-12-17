import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(const float* input, const float* weight, float* output, const float* bias, 
                                        int N, int C_in, int C_out, int L_in, int L_out, 
                                        int kernel_size, int stride, int padding, int dilation,
                                        int stride_input, int stride_output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    int n = idx / (C_out * L_out);
    int c_out = (idx / L_out) % C_out;
    int l_out = idx % L_out;

    int c_in = c_out;
    int l_in_start = (l_out - padding) / stride;

    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_in_start + k * dilation;
        if (l_in < 0 || l_in >= L_in) continue;

        int input_idx = n * stride_input * C_in + c_in * stride_input + l_in;
        float val = input[input_idx];

        int weight_idx = c_out * C_in * kernel_size + k;
        sum += val * weight[weight_idx];
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int L_out = (L_in - padding) / stride + kernel_size * dilation;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    int stride_input = input.stride(0) * C_in + input.stride(2);
    int stride_output = output.stride(0) * C_out + output.stride(2);

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        N, C_in, C_out, L_in, L_out,
        kernel_size, stride, padding, dilation,
        stride_input, stride_output
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int dilation);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x, 
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype),
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )