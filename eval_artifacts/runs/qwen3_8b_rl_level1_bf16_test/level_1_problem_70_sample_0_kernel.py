import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D ConvTranspose
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    bool use_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input indices for each channel in the output
    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in_start = d_out * stride_d - kd * dilation_d - padding_d;
            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in_start = h_out * stride_h - kh * dilation_h - padding_h;
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in_start = w_out * stride_w - kw * dilation_w - padding_w;
                    
                    // Check if input indices are within bounds
                    if (d_in_start >= 0 && d_in_start < D_in &&
                        h_in_start >= 0 && h_in_start < H_in &&
                        w_in_start >= 0 && w_in_start < W_in) {
                        
                        int input_idx = n * C_in * D_in * H_in * W_in +
                                        c_in * D_in * H_in * W_in +
                                        d_in_start * H_in * W_in +
                                        h_in_start * W_in +
                                        w_in_start;
                        sum += input[input_idx] * weight[c_in * C_out + c_out];
                    }
                }
            }
        }
    }

    if (use_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_d - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_h - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_w - 2 * padding + output_padding;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding,
        dilation, dilation, dilation,
        bias.defined()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kernel_size, int stride, int padding, int output_padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.groups = groups
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get parameters
        in_channels = self.conv_transpose3d.in_channels
        out_channels = self.conv_transpose3d.out_channels
        kernel_size = self.conv_transpose3d.kernel_size[0]  # Assuming square kernel
        stride = self.conv_transpose3d.stride[0]
        padding = self.conv_transpose3d.padding[0]
        output_padding = self.conv_transpose3d.output_padding[0]
        dilation = self.conv_transpose3d.dilation[0]
        
        # Get parameters from submodule
        weight = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0)
        
        # Check if bias exists
        use_bias = self.conv_transpose3d.bias is not None
        
        return conv_transpose3d.conv_transpose3d_cuda(
            x, weight, bias, kernel_size, stride, padding, output_padding, dilation
        )