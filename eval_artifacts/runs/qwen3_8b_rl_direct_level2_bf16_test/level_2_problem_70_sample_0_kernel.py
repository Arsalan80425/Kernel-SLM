import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, sigmoid, scaling, and residual add
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_sigmoid_scale_add_kernel(
    const float* weight, const float* bias,
    const float* x, float* output,
    int M, int K, int N,
    float scaling_factor) {
    
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load bias
    float* bias_ptr = sdata;
    *bias_ptr = bias[row];
    __syncthreads();

    // Compute GEMM
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = x[row * K + k] * weight[k * N + row];
        sum += val;
    }
    sum += bias[row];
    __syncthreads();

    // Apply sigmoid, scaling, and add residual
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    output[row * N + threadIdx.x] = sigmoid_val * scaling_factor + sum;
}

torch::Tensor gemm_sigmoid_scale_add_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = sizeof(float) * block_size;

    gemm_sigmoid_scale_add_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        x.data_ptr<float>(), output.data_ptr<float>(),
        M, K, N, scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_sigmoid_scale_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
gemm_ext = load_inline(
    name='gemm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return gemm_ext.gemm_sigmoid_scale_add_cuda(
            x, self.gemm.weight, self.gemm.bias, self.scaling_factor
        )