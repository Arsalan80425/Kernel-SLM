import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                        int N, int C_in, int H_in, int W_in, int C_out, int H_out, int W_out, 
                                        int kernel_size, int stride, int padding, int output_padding, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in_per_group = C_in / groups;
    int c_in_group = c_out % groups * c_in_per_group + (c_out / groups) * C_out / groups * c_in_per_group;
    int w_in_start = h_out * stride - padding - output_padding;
    int h_in_start = w_out * stride - padding - output_padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + i;
            int w_in = w_in_start + j;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in_idx = c_in_group + i * kernel_size + j;
                sum += input[n * C_in * H_in * W_in + c_in_idx * H_in * W_in + h_in * W_in + w_in] * weight[c_in_idx * C_out / groups + c_out / groups];
            }
        }
    }

    if (bias) sum += bias[c_out / groups];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int output_padding, int groups) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in/groups, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out/groups)");
    
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel = kernel_size;
    int stride_s = stride;
    int padding_p = padding;
    int output_pad = output_padding;
    int G = groups;

    int H_out = (H_in - 1) * stride + kernel - 2 * padding + output_pad;
    int W_out = (W_in - 1) * stride + kernel - 2 * padding + output_pad;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out, kernel, stride_s, padding_p, output_pad, G
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int output_padding, int groups);
"""

conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_ext.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([]),
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )