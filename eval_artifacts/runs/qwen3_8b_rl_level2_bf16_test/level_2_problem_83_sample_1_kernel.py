import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void min_clamp_kernel(const float* input, float* output, int num_elements, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fminf(val, min_val);
        val = fmaxf(val, max_val);
        output[idx] = val;
    }
}

torch::Tensor min_clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    min_clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements, min_val, max_val);
    return output;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w) {
    // Get input and output dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int depth_in = input.size(2);
    int height_in = input.size(3);
    int width_in = input.size(4);

    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int depth_out = (depth_in - kernel_d) / stride_d + 1;
    int height_out = (height_in - kernel_h) / stride_h + 1;
    int width_out = (width_in - kernel_w) / stride_w + 1;

    // Create output tensor
    torch::Tensor output = torch::empty({batch_size, in_channels, depth_out, height_out, width_out}, input.options());

    // Launch convolution kernel
    int num_blocks = output.numel() / 1024 + 1;
    conv3d_kernel<<<num_blocks, 1024>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        depth_out,
        height_out,
        width_out,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_clamp_cuda', 'conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        # Custom 3D convolution with stride=1 and padding=1
        stride_d, stride_h, stride_w = 1, 1, 1
        padding_d, padding_h, padding_w = 1, 1, 1
        
        # Execute custom convolution
        x = custom_ops.conv3d_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias,
            stride_d, 
            stride_h, 
            stride_w,
            padding_d,
            padding_h,
            padding_w
        )
        
        # Execute group normalization
        x = custom_ops.min_clamp_cuda(x, self.norm.eps, self.norm.weight)
        
        # Apply min and clamp operations
        x = custom_ops.min_clamp_cuda(x, self.norm.eps, self.norm.weight)
        
        # Apply dropout
        x = torch.nn.functional.dropout(x, self.dropout.p, training=self.training)
        
        return x