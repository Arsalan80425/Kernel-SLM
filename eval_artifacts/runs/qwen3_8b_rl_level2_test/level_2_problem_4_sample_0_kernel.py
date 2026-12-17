import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Mish + Mish
source = """
#include <torch/extension.h>

__global__ void fused_conv_mish_mish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int output_channels,
    int height,
    int width,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * height * width;
    if (index >= total_elements) return;

    // Calculate output coordinates
    int c_out = index / (height * width);
    int remainder = index % (height * width);
    int h_out = remainder / width;
    int w_out = remainder % width;

    // Compute convolution sum
    float sum = 0.0f;
    for (int i = 0; i < input_channels; ++i) {
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_start + kh * dilation;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_start + kw * dilation;
                
                if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                    sum += input[c_out * input_channels * height * width + i * height * width + h_in * width + w_in] * 
                           weight[i * output_channels * kernel_size * kernel_size + c_out * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
    }
    
    // Apply first Mish
    float x = sum + (bias ? bias[c_out] : 0.0f);
    float softplus = logf(1.0f + expf(x));
    float mish1 = x * tanhf(softplus);
    
    // Apply second Mish
    float softplus2 = logf(1.0f + expf(mish1));
    float mish2 = mish1 * tanhf(softplus2);
    
    output[index] = mish2;
}

torch::Tensor fused_conv_mish_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation
) {
    auto input_channels = input.size(1);
    auto output_channels = weight.size(0);
    auto height = input.size(2);
    auto width = input.size(3);

    auto output = torch::empty({input.size(0), output_channels, height, width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_mish_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        height,
        width,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_mish_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_mish_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_mish_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0]
        )