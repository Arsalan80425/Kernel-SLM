import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + division + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_relu_kernel(
    const float* input,
    const float* weight,
    float* output,
    int divisor,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Decompose index into 4D output indices
    int n = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Compute input window coordinates
    int h_in_start = h_out * stride_h;
    int w_in_start = w_out * stride_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int input_idx = n * in_channels * input_h * input_w +
                               c * input_h * input_w +
                               h_in * input_w +
                               w_in;
                sum += input[input_idx] * weight[kh * kernel_w + kw];
            }
        }
    }

    // Apply operations
    float val = sum / divisor;
    output[idx] = (val > 0) ? val : 0.01f * val;
}

torch::Tensor fused_conv_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int divisor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, H, W)");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    TORCH_CHECK(kernel_size == kernel_h && kernel_size == kernel_w, "Kernel dimensions mismatch");
    
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        divisor,
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int divisor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_leaky_relu_cuda(
            x,
            self.conv.weight,
            self.divisor,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1]
        )