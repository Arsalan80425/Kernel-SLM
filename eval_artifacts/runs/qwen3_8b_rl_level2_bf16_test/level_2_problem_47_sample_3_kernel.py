import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for Conv3d and fused Mish+Tanh
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

// Fused Mish+Tanh kernel
__global__ void mish_tanh_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float softplus = log1pf(expf(x));
        float mish = x * tanhf(softplus);
        output[idx] = tanhf(mish);
    }
}

torch::Tensor mish_tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

// Conv3d with optimized stride/padding handling
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> bias, 
                          std::vector<int64_t> stride, std::vector<int64_t> padding) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int K = weight.size(0);
    int C_out = K;
    int D_out = (D_in + 2 * padding[0] - weight.size(2)) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - weight.size(3)) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - weight.size(4)) / stride[2] + 1;

    auto output = torch::empty({N, K, D_out, H_out, W_out}, input.options());

    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = (N * K * D_out * H_out * W_out + block_size - 1) / block_size;

    const int input_stride[] = {
        input.stride(0), input.stride(1), input.stride(2), input.stride(3), input.stride(4)
    };
    const int weight_stride[] = {
        weight.stride(0), weight.stride(1), weight.stride(2), weight.stride(3), weight.stride(4)
    };

    conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight_ptr,
        bias_ptr,
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        K,
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        input_stride,
        weight_stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mish_tanh_cuda(torch::Tensor input);
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          std::vector<int64_t> stride, std::vector<int64_t> padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_tanh_cuda', 'conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        # Extract parameters
        weight = self.conv.weight
        bias = self.conv.bias
        stride = self.conv.stride
        padding = self.conv.padding

        # Execute fused Conv3d and activation
        conv_out = fused_ops.conv3d_cuda(
            x, weight, bias, 
            std::vector<int64_t>{stride[0], stride[1], stride[2]},
            std::vector<int64_t>{padding[0], padding[1], padding[2]}
        )
        
        # Execute fused Mish+Tanh
        return fused_ops.mish_tanh_cuda(conv_out)