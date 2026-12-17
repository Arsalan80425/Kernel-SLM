import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_hardswish_kernel(
    const float* input, const float* add_input, float* output,
    const float* weight, const float* bias,
    int batch_size, int in_channels, int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    // Decompose index into 5D output dimensions
    int n = idx / (out_channels * D_out * H_out * W_out);
    int remainder = idx % (out_channels * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial indices
    int d_start = d_out * stride - output_padding - padding;
    int h_start = h_out * stride - output_padding - padding;
    int w_start = w_out * stride - output_padding - padding;

    // Compute sum of input elements in receptive field
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate input channel index
                int c_in = (c_out * in_channels + c_out % in_channels) / out_channels;
                int input_idx = n * in_channels * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                
                sum += input[input_idx] * weight[c_out * in_channels + c_in];
            }
        }
    }

    // Apply bias and activation
    float val = (sum + bias[c_out]) * (fmaxf(0.0f, fminf(val + 3.0f, 6.0f)) / 6.0f);
    output[idx] = val;
}

torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor add_input,
    torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
) {
    // Calculate output dimensions
    int D_out = (input.size(2) - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (input.size(3) - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (input.size(4) - 1) * stride + kernel_size - 2 * padding + output_padding;
    
    torch::Tensor output = torch::empty({input.size(0), weight.size(0), D_out, H_out, W_out}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        add_input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input.size(0),
        input.size(1),
        weight.size(0),
        input.size(2),
        input.size(3),
        input.size(4),
        D_out,
        H_out,
        W_out,
        kernel_size,
        stride,
        padding,
        output_padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor add_input,
    torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        return conv_ext.conv_transpose_add_hardswish_cuda(
            x, add_input,
            self.conv_transpose.weight, self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )