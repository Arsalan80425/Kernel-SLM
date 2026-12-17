import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution and bias
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    bool use_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    // Calculate 4D indices
    int n = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int i = remaining / output_w;
    int j = remaining % output_w;

    // Calculate input window start positions
    int input_start_h = i * stride_h - padding_h;
    int input_start_w = j * stride_w - padding_w;

    float sum = 0.0f;
    for (int ch = 0; ch < in_channels; ++ch) {
        // Calculate input window bounds
        int h_end = input_start_h + kernel_h;
        int w_end = input_start_w + kernel_w;

        // Check if window is within bounds
        if (h_end > input_h || w_end > input_w) {
            continue;  // Skip invalid windows
        }

        // Calculate input indices
        int input_idx = n * in_channels * input_h * input_w +
                        ch * input_h * input_w +
                        input_start_h * input_w +
                        input_start_w;
        
        // Calculate weight indices
        int weight_idx = ch * kernel_h * kernel_w +
                         input_start_h * kernel_w +
                         input_start_w;
        
        // Load values
        float input_val = input[input_idx];
        float weight_val = weight[weight_idx];
        sum += input_val * weight_val;

        // Apply bias if needed
        if (use_bias) {
            sum += bias[c];
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    bool use_bias,
    torch::Tensor bias
) {
    // Get tensor dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    // Calculate output dimensions
    int output_h = (input_h + 2 * padding_h - kernel_size) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_size) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());

    // Determine kernel parameters
    int kernel_size = weight.size(2);
    
    // Launch kernel
    int total_elements = batch_size * in_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_channels,  // groups == in_channels for depthwise
        kernel_size,
        kernel_size,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        input_h,
        input_w,
        output_h,
        output_w,
        use_bias,
        use_bias ? bias.contiguous().data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    bool use_bias,
    torch::Tensor bias
);
"""

# Load the CUDA extension
fused_conv2d = load_inline(
    name='fused_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv2d.fused_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.bias is not None,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0)
        )