import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D convolution + Mish + Tanh
source = """
#include <torch/extension.h>

__global__ void conv_mish_tanh_kernel(
    const float* input, float* output,
    int batch_size, int in_channels,
    int out_channels, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int input_D_stride, int input_H_stride, int input_W_stride,
    int output_D_stride, int output_H_stride, int output_W_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = batch_size * out_channels * D * H * W;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * D * H * W);
    int rem = idx % (out_channels * D * H * W);
    int c_out = rem / (D * H * W);
    rem %= (D * H * W);
    int d_out = rem / (H * W);
    rem %= (H * W);
    int h_out = rem / W;
    int w_out = rem % W;

    // Calculate input window start indices
    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * in_channels * D * H * W +
                                   c_in * D * H * W +
                                   d_in * H * W +
                                   h_in * W +
                                   w_in;
                    sum += input[input_idx];
                }
            }
        }
    }

    float mean = sum / (kernel_D * kernel_H * kernel_W);
    float var = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * in_channels * D * H * W +
                                   c_in * D * H * W +
                                   d_in * H * W +
                                   h_in * W +
                                   w_in;
                    var += (input[input_idx] - mean) * (input[input_idx] - mean);
                }
            }
        }
    }
    var /= (kernel_D * kernel_H * kernel_W);
    float std = sqrtf(var + 1e-5f);

    float x = (input_val - mean) / std;
    float hard_swish = x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f;
    float mish = x * tanhf(hard_swish);
    float tanh_val = tanhf(mish);

    int output_idx = n * out_channels * D * H * W +
                   c_out * D * H * W +
                   d_out * H * W +
                   h_out * W +
                   w_out;
    output[output_idx] = tanh_val;
}

torch::Tensor conv_mish_tanh_cuda(
    torch::Tensor input,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int out_channels = in_channels;
    int D_out = (D + 2 * padding_D - kernel_D) / stride_D + 1;
    int H_out = (H + 2 * padding_H - kernel_H) / stride_H + 1;
    int W_out = (W + 2 * padding_W - kernel_W) / stride_W + 1;

    auto output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_mish_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels,
        out_channels, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        input.stride(2), input.stride(3), input.stride(4),
        output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mish_tanh_cuda(torch::Tensor input, int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        return conv_ext.conv_mish_tanh_cuda(x, kernel_size[0], kernel_size[1], kernel_size[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2])