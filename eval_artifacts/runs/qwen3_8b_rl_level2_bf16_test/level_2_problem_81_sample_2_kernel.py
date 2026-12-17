import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM and activation kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_gemm_activation_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M, int K, int N,
    float beta) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = row * K + k;
        int weight_idx = k * N + col;
        float val = input[input_idx] * weight[weight_idx];
        sum += val;
    }
    sum += bias[col];

    // Apply activation sequence
    float swish = sum * sigmoid(sum);
    float div = swish * beta;
    float clamped = fminf(fmaxf(div, -1.0f), 1.0f);
    float tanh_val = tanhf(clamped);
    output[idx] = fminf(fmaxf(tanh_val, -1.0f), 1.0f);
}

torch::Tensor gemm_activation_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float beta) {
    
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_gemm_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, K, N,
        beta
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float beta);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return fused_ops.gemm_activation_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            0.5
        )