import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Softmax + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_transpose_softmax_sigmoid_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int D_out, int H_out, int W_out,
    int stride_input_d, int stride_input_h, int stride_input_w,
    int stride_input_c, int stride_input_b,
    int stride_weight_d, int stride_weight_h, int stride_weight_w,
    int stride_weight_c, int stride_weight_b
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * D_out * H_out * W_out) return;

    int n = index / (out_channels * D_out * H_out * W_out);
    int c_out = (index / (D_out * H_out * W_out)) % out_channels;
    int d_out = (index / (H_out * W_out)) % D_out;
    int h_out = (index / W_out) % H_out;
    int w_out = index % W_out;

    float sum = 0.0f;

    for (int d_in = 0; d_in < kernel_d; ++d_in) {
        int d_start = d_out * stride_d - d_in - padding_d;
        if (d_start < 0 || d_start >= D_out) continue;

        for (int h_in = 0; h_in < kernel_h; ++h_in) {
            int h_start = h_out * stride_h - h_in - padding_h;
            if (h_start < 0 || h_start >= H_out) continue;

            for (int w_in = 0; w_in < kernel_w; ++w_in) {
                int w_start = w_out * stride_w - w_in - padding_w;
                if (w_start < 0 || w_start >= W_out) continue;

                int input_idx = n * stride_input_b + c_in * stride_input_c + d_in * stride_input_d + h_in * stride_input_h + w_in * stride_input_w;
                float val = input[input_idx] * weight[c_out * stride_weight_c + d_in * stride_weight_d + h_in * stride_weight_h + w_in * stride_weight_w];

                if (bias) val += bias[c_out * stride_weight_b];

                sum += val;
            }
        }
    }

    float max_val = logf(sum);
    float inv_sum = 1.0f / sum;

    output[index] = expf((sum - max_val) * inv_sum) * inv_sum;
}

torch::Tensor fused_conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int out_channels = weight.size(0);
    int D_out = (D_in - padding_d - output_padding_d) / stride_d + 1;
    int H_out = (H_in - padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in - padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        D_out, H_out, W_out,
        input.stride(2), input.stride(3), input.stride(4),
        input.stride(1), input.stride(0),
        weight.stride(1), weight.stride(2), weight.stride(3),
        weight.stride(0), weight.stride(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        bias = self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.tensor([])
        
        return fused_ops.fused_conv_transpose_softmax_sigmoid_cuda(
            x,
            self.conv_transpose.weight,
            bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2]
        )