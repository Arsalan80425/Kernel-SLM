import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear, sigmoid, and sum operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_linear_sigmoid_sum_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_size,
    int hidden_size
) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;

    for (int i = tid; i < input_size; i += blockDim.x) {
        float val = input[batch_idx * input_size + i];
        val = val * weight[i * hidden_size + tid];
        val += bias[tid];
        sum += val;
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        output[batch_idx] = 1.0f / (1.0f + expf(-sum));
    }
}

torch::Tensor fused_linear_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    fused_linear_sigmoid_sum_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return fused_ops.fused_linear_sigmoid_sum_cuda(x, self.linear.weight, self.linear.bias)