import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kd, int kh, int kw,
    int input_d, int input_h, int input_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int output_d, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_d * output_h * output_w) return;

    // Decompose index
    int n = idx / (out_channels * output_d * output_h * output_w);
    int rem = idx % (out_channels * output_d * output_h * output_w);
    int c_out = rem / (output_d * output_h * output_w);
    rem = rem % (output_d * output_h * output_w);
    int d_out = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h_out = rem / output_w;
    int w_out = rem % output_w;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd_idx = 0; kd_idx < kd; ++kd_idx) {
        int d_in = d_start + kd_idx * dilation_d;
        if (d_in < 0 || d_in >= input_d) continue;

        for (int kh_idx = 0; kh_idx < kh; ++kh_idx) {
            int h_in = h_start + kh_idx * dilation_h;
            if (h_in < 0 || h_in >= input_h) continue;

            for (int kw_idx = 0; kw_idx < kw; ++kw_idx) {
                int w_in = w_start + kw_idx * dilation_w;
                if (w_in < 0 || w_in >= input_w) continue;

                // Calculate input channel index
                int in_c = (c_out * in_channels) / out_channels;
                int weight_offset = in_c * kd * kh * kw + kd_idx * kh * kw + kh_idx * kw + kw_idx;
                sum += input[(n * in_channels + in_c) * input_d * input_h * input_w + d_in * input_h * input_w + h_in * input_w + w_in] * weight[weight_offset];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kd = weight.size(2);
    int kh = weight.size(3);
    int kw = weight.size(4);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);
    int stride_d = stride[0], stride_h = stride[1], stride_w = stride[2];
    int padding_d = padding[0], padding_h = padding[1], padding_w = padding[2];
    int dilation_d = dilation[0], dilation_h = dilation[1], dilation_w = dilation[2];

    // Calculate output dimensions
    int output_d = (input_d + 2 * padding_d - dilation_d * (kd - 1) - 1) / stride_d + 1;
    int output_h = (input_h + 2 * padding_h - dilation_h * (kh - 1) - 1) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kw - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kd, kh, kw,
        input_d, input_h, input_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.stride,
            self.conv3d.padding,
            self.conv3d.dilation
        )