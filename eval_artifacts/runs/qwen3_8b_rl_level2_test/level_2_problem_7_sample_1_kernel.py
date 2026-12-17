import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused activation functions and bias addition
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void fused_act_bias_kernel(const float* input, const float* bias, float* output, int num_elements, int bias_shape) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < num_elements; i += blockDim.x * gridDim.x) {
        float val = input[i];
        val = fmaxf(val, 0.0f); // ReLU
        val = (val > 0.0f) ? val : 0.01f * val; // LeakyReLU
        val = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val))); // GELU
        val = 1.0f / (1.0f + expf(-val)); // Sigmoid
        val += bias[bias_shape * (i % bias_shape)];
        output[i] = val;
    }
}

torch::Tensor fused_act_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_shape = bias.size(0);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_act_bias_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), num_elements, bias_shape);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_act_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_act_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_act_bias_cuda(x, self.bias)
        return x