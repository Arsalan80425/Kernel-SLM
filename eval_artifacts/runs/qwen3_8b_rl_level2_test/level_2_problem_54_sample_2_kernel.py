import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + LeakyReLU + GELU
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* multiplier,
    float* output,
    int batch_size,
    int out_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int padding_h,
    int padding_w,
    float negative_slope,
    float alpha,
    float beta
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * height * width) return;

    int b = index / (out_channels * height * width);
    int remaining = index % (out_channels * height * width);
    int c = remaining / (height * width);
    remaining %= (height * width);
    int h = remaining / width;
    int w = remaining % width;

    // Calculate input window start positions
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_h = input_h_start + kh * dilation_h;
            int input_w = input_w_start + kw * dilation_w;
            
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = b * in_channels * height * width +
                                c * height * width +
                                input_h * width +
                                input_w;
                float val = input[input_idx] * multiplier[c];
                
                // Apply LeakyReLU
                float leaky_relu = val > 0 ? val : val * negative_slope;
                
                // Apply GELU approximation
                float gelu = leaky_relu * 0.5f * (1.0f + tanhf(0.7978845608f * (leaky_relu + 0.044715f * leaky_relu * leaky_relu * leaky_relu)));
                
                sum += gelu;
            }
        }
    }

    output[index] = sum;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int padding_h,
    int padding_w,
    float negative_slope,
    float alpha,
    float beta
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    // Get output dimensions
    int output_h = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    // Create output tensor
    auto output = torch::empty({batch_size, multiplier.size(0), output_h, output_w}, input.options());
    
    // Launch kernel
    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        multiplier.size(0),
        height,
        width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        padding_h,
        padding_w,
        negative_slope,
        alpha,
        beta
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int padding_h,
    int padding_w,
    float negative_slope,
    float alpha,
    float beta
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        # Get convolution parameters
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        dilation_h, dilation_w = self.conv.dilation
        padding_h, padding_w = self.conv.padding
        
        # Get activation parameters
        negative_slope = self.leaky_relu.negative_slope
        alpha = self.leaky_relu.alpha
        beta = self.leaky_relu.beta
        
        return fused_ops.fused_ops_cuda(
            x,
            self.multiplier,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            padding_h,
            padding_w,
            negative_slope,
            alpha,
            beta
        )