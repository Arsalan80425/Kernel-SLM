import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused conv + min + tanh operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_min_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int H_out, int W_out,
    int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h = hw / W_out;
    int w = hw % W_out;

    float min_val = INFINITY;

    for (int c_out = 0; c_out < C_out; ++c_out) {
        int start_h = h * stride_h - pad_h;
        int start_w = w * stride_w - pad_w;

        for (int i = 0; i < kernel_h; ++i) {
            int h_in = start_h + i * dilation_h;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int j = 0; j < kernel_w; ++j) {
                int w_in = start_w + j * dilation_w;
                if (w_in < 0 || w_in >= W_in) continue;

                int c_in = c_out;  // Assuming input is [N, C_in, H_in, W_in]
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];

                min_val = fminf(min_val, val);
            }
        }
    }

    float tanh_val = tanhf(min_val);
    tanh_val = tanhf(tanh_val);

    output[idx] = tanh_val;
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_h_ = kernel_h;
    int kernel_w_ = kernel_w;
    int stride_h_ = stride_h;
    int stride_w_ = stride_w;
    int pad_h_ = pad_h;
    int pad_w_ = pad_w;
    int dilation_h_ = dilation_h;
    int dilation_w_ = dilation_w;

    int H_out = (H_in + 2 * pad_h_ - dilation_h_ * (kernel_h_ - 1) - kernel_h_) / stride_h_ + 1;
    int W_out = (W_in + 2 * pad_w_ - dilation_w_ * (kernel_w_ - 1) - kernel_w_) / stride_w_ + 1;

    auto output = torch::empty({N, 1, H_out, W_out}, input.options());

    int total_elements = N * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_h_, kernel_w_,
        stride_h_, stride_w_,
        pad_h_, pad_w_,
        dilation_h_, dilation_w_,
        H_out, W_out,
        weight.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        pad_h = self.conv.padding[0]
        pad_w = self.conv.padding[1]
        dilation_h = self.conv.dilation[0]
        dilation_w = self.conv.dilation[1]
        
        return fused_ops.fused_conv_min_tanh_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w
        )