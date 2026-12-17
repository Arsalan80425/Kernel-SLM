import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, const float* scaling_factor, const float* bias, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val *= scaling_factor[idx];
        val = tanhf(val);
        val *= bias[idx];
        val = 1.0f / (1.0f + expf(-val));
        output[idx] = val;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling_factor, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        scaling_factor.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);

    const int C_out = weight.size(0);
    const int D_out = D_in - kernel_size + 1;
    const int H_out = H_in - kernel_size + 1;
    const int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const float* input_ptr = input.contiguous().data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = N * C_out * D_out * H_out * W_out;

    const int kernel_dim = kernel_size * kernel_size * kernel_size;
    const int stride = kernel_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input_ptr,
        weight_ptr,
        bias_ptr,
        output.data_ptr<float>(),
        N,
        C_in,
        C_out,
        D_in,
        D_out,
        H_in,
        H_out,
        W_in,
        W_out,
        kernel_dim,
        stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling_factor, torch::Tensor bias);
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda', 'conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = fused_ops.conv3d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        return fused_ops.fused_activation_cuda(x, self.scaling_factor, self.bias)