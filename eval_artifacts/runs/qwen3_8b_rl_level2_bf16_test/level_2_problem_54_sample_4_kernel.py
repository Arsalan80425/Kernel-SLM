import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GELU and Add operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void gelu_add_kernel(const float* input, const float* multiplier, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float m = multiplier[idx];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = gelu * m;
    }
}

torch::Tensor fused_gelu_add_cuda(torch::Tensor input, torch::Tensor multiplier) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w) {
    TORCH_CHECK(x.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");

    const int batch_size = x.size(0);
    const int in_channels = x.size(1);
    const int input_h = x.size(2);
    const int input_w = x.size(3);
    const int out_channels = weight.size(0);
    const int kernel_h = weight.size(2);
    const int kernel_w = weight.size(3);

    const int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    const int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_h, output_w}, x.options());

    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    const float *input_ptr = x.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = batch_size * out_channels * output_h * output_w;

    conv2d_kernel<<<grid_size, block_size>>>(
        input_ptr,
        weight_ptr,
        bias_ptr,
        output_ptr,
        in_channels,
        kernel_h,
        kernel_w,
        input_h,
        input_w,
        output_h,
        output_w,
        batch_size,
        out_channels,
        stride_h,
        stride_w,
        padding_h,
        padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_add_cuda(torch::Tensor input, torch::Tensor multiplier);
torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_add_cuda', 'conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        # Fused Conv2d + Mul + LeakyReLU + GELU
        return custom_ops.fused_gelu_add_cuda(
            custom_ops.conv2d_cuda(
                x, 
                self.conv.weight, 
                self.conv.bias, 
                self.conv.stride[0], 
                self.conv.stride[1], 
                self.conv.padding[0], 
                self.conv.padding[1]
            ),
            self.multiplier
        )