import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups,
    bool use_bias,
    const float* bias,
    int input_stride_n, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int weight_stride_c, int weight_stride_d, int weight_stride_h, int weight_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    int sum = 0.0f;

    for (int c = 0; c < groups; ++c) {
        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_in_start + kd;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_in_start + kh;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_in_start + kw;
                    if (w_in < 0 || w_in >= W_in) continue;

                    // Calculate input channel offset
                    int input_c = c * C / groups;
                    int input_idx = n * input_stride_n + input_c * input_stride_c + d_in * input_stride_d + h_in * input_stride_h + w_in * input_stride_w;
                    float input_val = input[input_idx];

                    // Calculate weight index
                    int weight_c = c * C_out / groups;
                    int weight_idx = weight_c * weight_stride_c + kd * weight_stride_d + kh * weight_stride_h + kw * weight_stride_w;
                    float weight_val = weight[weight_idx];

                    sum += input_val * weight_val;
                }
            }
        }
    }

    // Apply bias if needed
    if (use_bias) {
        sum += bias[c_out * groups];
    }

    // Calculate output index
    int output_idx = n * output_stride_n + c_out * output_stride_c + d_out * output_stride_d + h_out * output_stride_h + w_out * output_stride_w;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
) {
    // Calculate output dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_d = kernel_size[0], kernel_h = kernel_size[1], kernel_w = kernel_size[2];
    int stride_d = stride[0], stride_h = stride[1], stride_w = stride[2];
    int padding_d = padding[0], padding_h = padding[1], padding_w = padding[2];
    int output_padding_d = output_padding[0], output_padding_h = output_padding[1], output_padding_w = output_padding[2];

    int C_out = weight.size(1);
    int D_out = (D_in + 2 * padding_d - output_padding_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Get stride information
    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int weight_stride_c = weight.stride(1);
    int weight_stride_d = weight.stride(2);
    int weight_stride_h = weight.stride(3);
    int weight_stride_w = weight.stride(4);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_d = output.stride(2);
    int output_stride_h = output.stride(3);
    int output_stride_w = output.stride(4);

    // Launch kernel
    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups,
        use_bias,
        bias.const_data_ptr<float>(),
        input_stride_n, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        weight_stride_c, weight_stride_d, weight_stride_h, weight_stride_w,
        output_stride_n, output_stride_c, output_stride_d, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding, int64_t groups);
"""

# Load the CUDA extension
conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_cuda.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            list(self.conv_transpose3d.kernel_size),
            list(self.conv_transpose3d.stride),
            list(self.conv_transpose3d.padding),
            list(self.conv_transpose3d.output_padding),
            self.conv_transpose3d.groups
        )