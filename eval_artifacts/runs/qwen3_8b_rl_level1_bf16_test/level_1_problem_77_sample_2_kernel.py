import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;

    // Iterate over kernel positions
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_start = d_out * stride - padding - kd * dilation;
        if (d_start < 0 || d_start >= D_in) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_start = h_out * stride - padding - kh * dilation;
            if (h_start < 0 || h_start >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_start = w_out * stride - padding - kw * dilation;
                if (w_start < 0 || w_start >= W_in) continue;

                // Calculate input indices
                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d_start * H_in * W_in +
                               h_start * W_in +
                               w_start;
                
                // Calculate weight index
                int weight_idx = c_in * C_out * kernel_size * kernel_size * kernel_size +
                                 c_out * kernel_size * kernel_size * kernel_size +
                                 kd * kernel_size * kernel_size +
                                 kh * kernel_size +
                                 kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    // Apply scaling and bias
    sum *= 1.0f / (kernel_size * kernel_size * kernel_size);
    if (bias) sum += bias[c_out];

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
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_volume = kernel_size * kernel_size * kernel_size;
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        N, C_in, C_out, D_in, H_in, W_in, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation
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
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.dilation[0]
        )