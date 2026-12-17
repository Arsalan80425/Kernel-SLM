import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d with bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int N,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_channels * D_out * H_out * W_out) return;

    int n = idx / (out_channels * D_out * H_out * W_out);
    int rem = idx % (out_channels * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int c_in_group = c / groups;
    int c_out_group = c % groups;

    float sum = 0.0f;

    for (int d_in_start = d_out * stride - padding; d_in_start < d_out * stride + padding; d_in_start += stride) {
        for (int h_in_start = h_out * stride - padding; h_in_start < h_out * stride + padding; h_in_start += stride) {
            for (int w_in_start = w_out * stride - padding; w_in_start < w_out * stride + padding; w_in_start += stride) {
                int d_in_end = d_in_start + kernel_size;
                int h_in_end = h_in_start + kernel_size;
                int w_in_end = w_in_start + kernel_size;

                if (d_in_end > D_in || h_in_end > H_in || w_in_end > W_in) break;

                int c_in = c_in_group * kernel_size * kernel_size * kernel_size;
                int c_out = c_out_group * kernel_size * kernel_size * kernel_size;

                for (int kd = 0; kd < kernel_size; kd++) {
                    for (int kh = 0; kh < kernel_size; kh++) {
                        for (int kw = 0; kw < kernel_size; kw++) {
                            int d_in = d_in_start + kd;
                            int h_in = h_in_start + kh;
                            int w_in = w_in_start + kw;

                            if (d_in >= D_in || h_in >= H_in || w_in >= W_in) continue;

                            int input_idx = n * C * D_in * H_in * W_in +
                                            c_in + d_in * H_in * W_in +
                                            h_in * W_in + w_in;

                            float val = input[input_idx];

                            int weight_idx = c_out + kd * kernel_size * kernel_size +
                                             kh * kernel_size + kw;

                            sum += val * weight[weight_idx];
                        }
                    }
                }
            }
        }
    }

    if (bias) {
        sum += bias[c];
    }

    int output_idx = n * out_channels * D_out * H_out * W_out +
                     c * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int out_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_d - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_h - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_w - 2 * padding;

    auto output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C,
        out_channels,
        kernel_size,
        stride,
        padding,
        groups,
        N,
        C,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0]
        )