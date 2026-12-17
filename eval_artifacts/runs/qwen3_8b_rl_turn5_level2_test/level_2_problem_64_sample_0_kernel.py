import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, LogSumExp, and activation operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_ops_kernel(const float* input, float* output, int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    int batch = idx / out_features;
    int feature = idx % out_features;

    float sum = 0.0f;
    for (int i = 0; i < out_features; ++i) {
        sum += input[batch * out_features + i];
    }

    float max_val = -INFINITY;
    for (int i = 0; i < out_features; ++i) {
        max_val = fmaxf(max_val, input[batch * out_features + i]);
    }

    float log_sum = logf(block_reduce_sum(expf(sum - max_val))) + max_val;

    float x = log_sum;

    for (int i = 0; i < 2; ++i) {
        x = fmaxf(x * 0.01f, x);
    }

    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    for (int i = 0; i < 2; ++i) {
        gelu = 0.5f * gelu * (1.0f + tanhf(0.7978845608f * (gelu + 0.044715f * gelu * gelu * gelu)));
    }

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int out_features = input.size(1);
    int total_elements = batch_size * out_features;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        return fused_ops.fused_ops_cuda(x)