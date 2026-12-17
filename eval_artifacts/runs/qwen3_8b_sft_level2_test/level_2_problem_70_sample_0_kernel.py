import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, sigmoid, scaling, and residual addition
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int input_size,
    int hidden_size,
    int batch_size
) {
    const int batch_idx = blockIdx.x;
    const int row_idx = threadIdx.x;

    if (batch_idx >= batch_size || row_idx >= hidden_size) return;

    const float* input_row = input + batch_idx * input_size;
    const float* weight_row = weight + row_idx * input_size;
    const float* bias_ptr = bias + row_idx;

    float sum = 0.0f;
    for (int i = row_idx; i < input_size; i += blockDim.x) {
        float val = input_row[i] * weight_row[i];
        sum += val;
    }
    sum += *bias_ptr;

    float sigmoid_val = 1.0f / (1.0f + __expf(-sum));
    output[batch_idx * hidden_size + row_idx] = (sigmoid_val * scaling_factor) + sum;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    const int batch_size = input.size(0);
    const int input_size = input.size(1);
    const int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, input.options());

    const int block_size = 256;
    const dim3 grid(batch_size);
    const dim3 block(block_size);

    fused_gemm_sigmoid_scale_add_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        input_size,
        hidden_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sigmoid_scale_add_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor
        )