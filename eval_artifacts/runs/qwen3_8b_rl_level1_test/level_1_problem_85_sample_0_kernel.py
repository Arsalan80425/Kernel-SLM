import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused convolution and addition CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_add_kernel(const float* input, const float* kernel, const float* bias, float* output, 
                                      int batch_size, int in_channels, int H_out, int W_out, 
                                      int kernel_h, int kernel_w, int stride_h, int stride_w, 
                                      int padding_h, int padding_w, int dilation_h, int dilation_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = batch_size * in_channels * H_out * W_out;
    if (idx >= num_elements) return;

    int b = idx / (in_channels * H_out * W_out);
    int rem = idx % (in_channels * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= input.size(2)) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= input.size(3)) continue;
            sum += input[b * in_channels * input.size(2) * input.size(3) + 
                        c * input.size(2) * input.size(3) + 
                        h_in * input.size(3) + w_in];
        }
    }

    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor fused_conv_add_cuda(torch::Tensor input, torch::Tensor kernel, torch::Tensor bias, 
                                  int stride_h, int stride_w, int padding_h, int padding_w, 
                                  int dilation_h, int dilation_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_h = kernel.size(2);
    int kernel_w = kernel.size(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, in_channels, H_out, W_out}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_add_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        kernel.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_add_cuda(torch::Tensor input, torch::Tensor kernel, torch::Tensor bias, 
                                  int stride_h, int stride_w, int padding_h, int padding_w, 
                                  int dilation_h, int dilation_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, 
                 stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, 
                 dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size_h, kernel_size_w)
        self.stride = (stride_h, stride_w)
        self.padding = (padding_h, padding_w)
        self.dilation = (dilation_h, dilation_w)
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = torch.randn(self.in_channels, 1, self.kernel_size[0], self.kernel_size[1])
        bias = torch.randn(self.in_channels) if self.bias else torch.tensor([])
        return fused_ops.fused_conv_add_cuda(x, kernel, bias, 
                                             self.stride[0], self.stride[1], 
                                             self.padding[0], self.padding[1], 
                                             self.dilation[0], self.dilation[1])