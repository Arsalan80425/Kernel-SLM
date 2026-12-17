import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D transpose convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation,
    bool bias_enabled, float* bias,
    int stride_n, int stride_c_in, int stride_d_in, int stride_h_in, int stride_w_in,
    int stride_c_out, int stride_d_out, int stride_h_out, int stride_w_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into N, C_out, D_out, H_out, W_out
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window bounds
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    int total = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int d_input = d_start + k * dilation;
        for (int i = 0; i < kernel_size; ++i) {
            int h_input = h_start + i * dilation;
            for (int j = 0; j < kernel_size; ++j) {
                int w_input = w_start + j * dilation;

                // Check if input position is valid
                if (d_input >= 0 && d_input < D_in &&
                    h_input >= 0 && h_input < H_in &&
                    w_input >= 0 && w_input < W_in) {
                    
                    // Calculate input channel index
                    int c_in = c_out * C_in / C_out;
                    int input_idx = n * stride_c_in * D_in * H_in * W_in +
                                   c_in * stride_d_in * H_in * W_in +
                                   d_input * stride_h_in * W_in +
                                   h_input * stride_w_in +
                                   w_input;
                    
                    // Calculate weight index
                    int weight_idx = c_out * C_in * kernel_size * kernel_size * kernel_size +
                                   c_in * kernel_size * kernel_size * kernel_size +
                                   k * kernel_size * kernel_size +
                                   i * kernel_size +
                                   j;
                    
                    float val = input[input_idx] * weight[weight_idx];
                    total += val;
                }
            }
        }
    }

    if (bias_enabled) total += bias[c_out];

    int output_idx = n * stride_c_out * D_out * H_out * W_out +
                     c_out * stride_d_out * H_out * W_out +
                     d_out * stride_h_out * W_out +
                     h_out * stride_w_out +
                     w_out;

    output[output_idx] = total;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in, kernel_size, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_size_d = kernel_size;
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_size_d - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size_h - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size_w - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Calculate stride for input tensor
    auto input_strides = input.strides();
    int stride_n = input_strides[0];
    int stride_c_in = input_strides[1];
    int stride_d_in = input_strides[2];
    int stride_h_in = input_strides[3];
    int stride_w_in = input_strides[4];

    // Calculate stride for output tensor
    auto output_strides = output.strides();
    int stride_c_out = output_strides[1];
    int stride_d_out = output_strides[2];
    int stride_h_out = output_strides[3];
    int stride_w_out = output_strides[4];

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        bias.defined(), bias.data_ptr<float>(),
        stride_n, stride_c_in, stride_d_in, stride_h_in, stride_w_in,
        stride_c_out, stride_d_out, stride_h_out, stride_w_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv_transpose3d.kernel_size[0]
        stride = self.conv_transpose3d.stride[0]
        padding = self.conv_transpose3d.padding[0]
        dilation = self.conv_transpose3d.dilation[0]
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            kernel_size,
            stride,
            padding,
            dilation
        )