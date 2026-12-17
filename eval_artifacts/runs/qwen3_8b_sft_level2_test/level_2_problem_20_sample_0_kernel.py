import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// Fused operations kernel
__global__ void fused_ops_kernel(const float* conv_output, const float* bias, const float* original_x, float* output, int num_elements, int bias_shape) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const int b = idx / (bias_shape * original_x->size(2) * original_x->size(3) * original_x->size(4));
        const int c = (idx / original_x->size(2) / original_x->size(3) / original_x->size(4)) % bias_shape;
        const int d = (idx / original_x->size(3) / original_x->size(4)) % original_x->size(2);
        const int h = (idx / original_x->size(4)) % original_x->size(3);
        const int w = idx % original_x->size(4);
        
        float val = conv_output[idx] + bias[c];
        val += original_x[idx];
        val *= original_x[idx];
        val += original_x[idx];
        output[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor conv_output, torch::Tensor bias, torch::Tensor original_x) {
    auto output = torch::empty_like(conv_output);
    const int num_elements = conv_output.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        conv_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        original_x.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        bias.size(0)
    );
    return output;
}

// Custom ConvTranspose3d using cuDNN
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w,
                                int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto output_sizes = torch::IntArrayRef{
        input_sizes[0],
        weight_sizes[0],
        (input_sizes[2] + 2 * padding_d - output_padding_d) / stride_d + 1,
        (input_sizes[3] + 2 * padding_h - output_padding_h) / stride_h + 1,
        (input_sizes[4] + 2 * padding_w - output_padding_w) / stride_w + 1
    };

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    auto conv_desc = at::cuda::ConvTranspose3dDescriptor(
        input_sizes[0], input_sizes[1], input_sizes[2], input_sizes[3], input_sizes[4],
        weight_sizes[0], weight_sizes[1], weight_sizes[2], weight_sizes[3], weight_sizes[4],
        output_sizes[0], output_sizes[1], output_sizes[2], output_sizes[3], output_sizes[4],
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        1, 1, 1, 1, 1, 1,
        at::kFloat32, at::kFloat32, at::kFloat32
    );

    auto bias_desc = at::cuda::BiasDescriptor(bias);

    auto output = torch::empty(output_sizes, input.options());

    cublasLtConvTranspose3d(handle,
        conv_desc.get(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_desc.get(),
        output.data_ptr<float>(),
        input_strides(input),
        weight_strides(weight),
        output_strides(output),
        input_strides(input),
        weight_strides(weight),
        output_strides(output),
        c10::optional<torch::Tensor>(),
        0.0f, 1.0f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor conv_output, torch::Tensor bias, torch::Tensor original_x);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w,
                                int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Extract parameters and strides from the original module
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        
        # Get the original_x tensor from the conv_transpose output
        original_x = fused_ops.conv_transpose_cuda(x, weight, bias, stride[0], stride[1], stride[2], 
                                                  padding[0], padding[1], padding[2], 
                                                  output_padding[0], output_padding[1], output_padding[2])
        
        # Apply the fused operations
        return fused_ops.fused_ops_cuda(original_x, self.bias, original_x)