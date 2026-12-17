import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int dilation_D,
    int dilation_H,
    int dilation_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input indices
    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kd = 0; kd < kernel_D; ++kd) {
            int d_in = d_start + kd * dilation_D;
            if (d_in < 0 || d_in >= D_in) continue;
            
            for (int kh = 0; kh < kernel_H; ++kh) {
                int h_in = h_start + kh * dilation_H;
                if (h_in < 0 || h_in >= H_in) continue;
                
                for (int kw = 0; kw < kernel_W; ++kw) {
                    int w_in = w_start + kw * dilation_W;
                    if (w_in < 0 || w_in >= W_in) continue;

                    // Calculate weight index
                    int weight_idx = c_out * C_in * kernel_D * kernel_H * kernel_W +
                                     c_in * kernel_D * kernel_H * kernel_W +
                                     kd * kernel_H * kernel_W +
                                     kh * kernel_W +
                                     kw;
                    
                    // Calculate input index
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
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
    int C_in = input.size(1);
    int C_out = weight.size(0);
    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;
    int stride_D = stride;
    int stride_H = stride;
    int stride_W = stride;
    int padding_D = padding;
    int padding_H = padding;
    int padding_W = padding;
    int dilation_D = dilation;
    int dilation_H = dilation;
    int dilation_W = dilation;

    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * stride_D + kernel_D - 2 * padding_D + dilation_D;
    int H_out = (H_in - 1) * stride_H + kernel_H - 2 * padding_H + dilation_H;
    int W_out = (W_in - 1) * stride_W + kernel_W - 2 * padding_W + dilation_W;

    auto output = torch::empty({input.size(0), C_out, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        C_in,
        C_out,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        dilation_D,
        dilation_H,
        dilation_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
conv_transpose3d_extension = load_inline(
    name='conv_transpose3d_extension',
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
        return conv_transpose3d_extension.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.dilation
        )