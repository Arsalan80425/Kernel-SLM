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
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    bool has_bias,
    const float* bias,
    int M,
    int C,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C * H_out * W_out) return;

    // Compute output indices
    int n = idx / (C * H_out * W_out);
    int remaining = idx % (C * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    // Iterate over kernel elements
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh * dilation_h;
        if (h_in < 0 || h_in >= input_h) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw * dilation_w;
            if (w_in < 0 || w_in >= input_w) continue;

            // Calculate weight index
            int weight_idx = c * in_channels * kernel_h * kernel_w + 
                            (h_in * kernel_w + w_in) * in_channels + 
                            h_in * kernel_w + w_in;

            // Get input value
            int input_idx = n * in_channels * input_h * input_w + 
                           (c / groups) * input_h * input_w + 
                           h_in * input_w + 
                           w_in;

            float val = input[input_idx] * weight[weight_idx];

            sum += val;
        }
    }

    if (has_bias) sum += bias[c];

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels/groups, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D tensor");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int M = batch_size;
    int C = in_channels;
    int H_out = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    torch::Tensor output = torch::empty({M, C, H_out, W_out}, input.options());
    
    int total_elements = M * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        C,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        M,
        C,
        H_out,
        W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            groups
        )