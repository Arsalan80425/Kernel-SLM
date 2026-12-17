import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max, mean subtraction, and GELU
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_max_mean_sub_gelu_kernel(const float* input, float* output, int N, int M) {
    extern __shared__ float smem[];
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (batch_idx >= N) return;

    const float* row_input = input + batch_idx * M;
    float* row_output = output + batch_idx * M;

    // Compute max using shared memory
    smem[tid] = -INFINITY;
    for (int i = tid; i < M; i += blockDim.x) {
        smem[i] = row_input[i];
    }
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) {
            smem[tid] = fmaxf(smem[tid], smem[tid+s]);
        }
        __syncthreads();
    }

    float max_val = smem[0];
    float mean_val = max_val;

    // Apply GELU after subtraction
    for (int i = tid; i < M; i += blockDim.x) {
        float val = row_input[i] - mean_val;
        row_output[i] = 0.5f * val * (1.0f + erff(val * 0.7071067811865475f));
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int M = input.numel() / N;
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    dim3 grid(N);
    dim3 block(block_size);
    size_t smem_size = block_size * sizeof(float);
    
    fused_max_mean_sub_gelu_kernel<<<grid, block, smem_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        M
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int dim);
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
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        x = self.gemm(x)
        x = fused_ops.fused_ops_cuda(x, self.max_dim)
        return x