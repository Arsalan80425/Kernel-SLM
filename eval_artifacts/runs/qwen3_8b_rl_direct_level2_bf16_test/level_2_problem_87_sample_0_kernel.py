import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + subtract + mish
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void mish_subtract_kernel(const float* input, float* output, int num_elements, float sub1, float sub2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] - sub1 - sub2;
        float softplus = log1pf(expf(val));
        output[idx] = val * tanhf(softplus);
    }
}

torch::Tensor mish_subtract_cuda(torch::Tensor input, float sub1, float sub2) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_subtract_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements, sub1, sub2);
    return output;
}

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const float *input_ptr = input.data_ptr<float>();
    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = N * C_out * H_out * W_out;

    conv_kernel<<<grid_size / block_size, block_size>>>(
        input_ptr, weight_ptr, bias_ptr, output_ptr,
        N, C_in, H_in, W_in, C_out, kernel_size,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mish_subtract_cuda(torch::Tensor input, float sub1, float sub2);
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_subtract_cuda', 'conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        x = custom_ops.conv_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        x = custom_ops.mish_subtract_cuda(x, self.subtract_value_1, self.subtract_value_2)
        return x