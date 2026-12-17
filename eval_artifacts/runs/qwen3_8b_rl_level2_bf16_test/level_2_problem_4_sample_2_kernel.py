import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused Mish and ConvTranspose2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask);
    return val;
}

__global__ void mish_mish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float x = input[idx];
    float softplus_x = logf(1.0f + expf(x));
    float first_mish = x * tanhf(softplus_x);

    float softplus_first = logf(1.0f + expf(first_mish));
    float second_mish = first_mish * tanhf(softplus_first);

    output[idx] = second_mish;
}

torch::Tensor mish_mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_mish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, std::string padding) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const float* weight_ptr = weight.contiguous().data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    const float* input_ptr = input.contiguous().data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    int num_blocks = N * C_out * H_out * W_out;
    int threads_per_block = 256;
    int block_size = std::min(threads_per_block, num_blocks);

    conv2d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, bias_ptr,
        output_ptr,
        N, C_in, H_in, W_in,
        C_out, kernel_size,
        H_out, W_out,
        padding == "same" ? kernel_size : 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mish_mish_cuda(torch::Tensor input);
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, std::string padding);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_mish_cuda', 'conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0], 'same')  # 'same' padding for kernel_size=3