import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int H_out,
    int W_out,
    int C_out,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in_group = c_out * groups;
    int c_in = c_in_group % C_in;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = input_h_start + kh * dilation_h;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = input_w_start + kw * dilation_w;
            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_in_group / C_in * C_in * H_in * W_in + c_in * H_in * W_in + input_h * W_in + input_w;
                int weight_idx = c_in_group * C_in * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    std::vector<int64_t> dilation,
    int groups
) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto output_sizes = input_sizes;

    int kernel_h = weight_sizes[2];
    int kernel_w = weight_sizes[3];
    int stride_h = stride.size() > 0 ? stride[0] : 1;
    int stride_w = stride.size() > 0 ? stride[1] : 1;
    int padding_h = padding.size() > 0 ? padding[0] : 0;
    int padding_w = padding.size() > 0 ? padding[1] : 0;
    int output_padding_h = output_padding.size() > 0 ? output_padding[0] : 0;
    int output_padding_w = output_padding.size() > 0 ? output_padding[1] : 0;
    int dilation_h = dilation.size() > 0 ? dilation[0] : 1;
    int dilation_w = dilation.size() > 0 ? dilation[1] : 1;

    output_sizes[2] = (input_sizes[2] + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1 + output_padding_h;
    output_sizes[3] = (input_sizes[3] + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1 + output_padding_w;

    auto output = torch::empty(output_sizes, input.options());

    int N = input_sizes[0];
    int C_in = input_sizes[1];
    int H_in = input_sizes[2];
    int W_in = input_sizes[3];
    int C_out = weight_sizes[1];
    int H_out = output_sizes[2];
    int W_out = output_sizes[3];

    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_out, W_out, C_out,
        H_in, W_in, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        dilation_h, dilation_w, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding, std::vector<int64_t> dilation, int groups);
"""

# Load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([]),
            self.conv_transpose2d.stride,
            self.conv_transpose2d.padding,
            self.conv_transpose2d.output_padding,
            self.conv_transpose2d.dilation,
            self.conv_transpose2d.groups
        )