import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU + Softmax
source = """
#include <torch/extension.h>

__device__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gelu_softmax_kernel(const float* input, float* output, int batch_size, int out_features) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * out_features;
    float* row_output = output + row * out_features;

    // Compute max
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        max_val = fmaxf(max_val, row_input[i]);
    }
    max_val = block_reduce_max(max_val);

    // Compute sum(exp(x - max))
    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum_exp += expf(row_input[i] - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);

    // Compute GELU and Softmax
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float x = row_input[i];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        row_output[i] = gelu / sum_exp;
    }
}

torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int out_features = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    fused_gelu_softmax_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        return fused_ops.fused_gelu_softmax_cuda(x)