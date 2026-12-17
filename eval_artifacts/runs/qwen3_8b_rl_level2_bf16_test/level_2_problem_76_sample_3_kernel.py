import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, bias add, and ReLU
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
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

__global__ void gemm_add_bias_relu_kernel(const float* input, const float* weight, const float* bias, float* output, int in_features, int out_features, int batch_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    float sum = 0.0f;
    const float* input_row = input + row * in_features;
    const float* weight_col = weight + tid * in_features;

    for (int i = tid; i < in_features; i += num_threads) {
        sum += input_row[i] * weight_col[i];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        output[row * out_features] = fmaxf(sum + bias[row * out_features], 0.0f);
    }
}

torch::Tensor gemm_add_bias_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(0), "Input columns must match weight rows");
    TORCH_CHECK(bias.size(0) == weight.size(1), "Bias length must match weight columns");

    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(1);

    torch::Tensor output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256;
    gemm_add_bias_relu_kernel<<<batch_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_add_bias_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_add_bias_relu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.gemm_add_bias_relu_cuda(x, self.gemm.weight, self.bias)