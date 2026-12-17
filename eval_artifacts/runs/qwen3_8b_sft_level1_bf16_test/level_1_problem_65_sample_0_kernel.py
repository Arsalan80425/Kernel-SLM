import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups,
    bool use_bias,
    const float* bias,
    int64_t input_stride_n, int64_t input_stride_c, int64_t input_stride_h, int64_t input_stride_w,
    int64_t weight_stride_c_in, int64_t weight_stride_h, int64_t weight_stride_w,
    int64_t output_stride_n, int64_t output_stride_c, int64_t output_stride_h, int64_t output_stride_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B * C_out * H_out * W_out) return;

    int n = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in_group = c_out / groups;
    int c_out_group = c_out % groups;

    int input_start_h = h_out * stride_h - padding_h;
    int input_start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = input_start_h + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = input_start_w + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;

            int input_n = n;
            int input_c = c_in_group;
            int input_h_idx = input_h;
            int input_w_idx = input_w;

            sum += input[input_n * input_stride_n + input_c * input_stride_c + input_h_idx * input_stride_h + input_w_idx * input_stride_w];

            int weight_c_in = c_in_group;
            int weight_c_out = c_out_group;
            int weight_h = kh;
            int weight_w = kw;

            int weight_idx = weight_c_out * weight_stride_c_in + weight_c_in * weight_stride_c_in + weight_h * weight_stride_h + weight_w * weight_stride_w;

            sum += input[input_n * input_stride_n + input_c * input_stride_c + input_h_idx * input_stride_h + input_w_idx * input_stride_w] * weight[weight_idx];
        }
    }

    if (use_bias) {
        sum += bias[c_out];
    }

    output[n * output_stride_n + c_out * output_stride_c + h_out * output_stride_h + w_out * output_stride_w] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    bool use_bias,
    torch::Tensor bias
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in/group, H, W)");

    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (H_in - 1) * stride_h - 2 * padding_h + dilation_h * (kernel_h - 1) + 1;
    int W_out = (W_in - 1) * stride_w - 2 * padding_w + dilation_w * (kernel_w - 1) + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int64_t input_stride_n = input.stride(0);
    int64_t input_stride_c = input.stride(1);
    int64_t input_stride_h = input.stride(2);
    int64_t input_stride_w = input.stride(3);

    int64_t weight_stride_c_in = weight.stride(1);
    int64_t weight_stride_h = weight.stride(2);
    int64_t weight_stride_w = weight.stride(3);

    int64_t output_stride_n = output.stride(0);
    int64_t output_stride_c = output.stride(1);
    int64_t output_stride_h = output.stride(2);
    int64_t output_stride_w = output.stride(3);

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        use_bias,
        bias.data_ptr<float>(),
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        weight_stride_c_in, weight_stride_h, weight_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    bool use_bias,
    torch::Tensor bias
);
"""

# Compile and load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.dilation[1],
            self.conv_transpose2d.groups,
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )