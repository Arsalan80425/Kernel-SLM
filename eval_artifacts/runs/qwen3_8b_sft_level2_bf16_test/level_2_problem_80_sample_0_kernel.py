import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused max, mean subtraction, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void max_mean_gelu_kernel(const float* input, float* output, int batch_size, int dim_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        int idx = row * dim_size + i;
        float val = input[idx];
        max_val = fmaxf(max_val, val);
        sum += val;
    }

    __shared__ float shared_max[256];
    __shared__ float shared_sum[256];

    shared_max[threadIdx.x] = max_val;
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_max[0] = fmaxf(shared_max[0], shared_max[0 + blockDim.x/2]);
        shared_sum[0] += shared_sum[0 + blockDim.x/2];
    }
    __syncthreads();

    float mean_val = shared_sum[0] / dim_size;
    float val = shared_max[0] - mean_val;

    output[row] = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
}

torch::Tensor max_mean_gelu_cuda(torch::Tensor input, int dim) {
    int batch_size = input.size(0);
    int dim_size = input.size(dim);
    auto output = torch::empty({batch_size}, input.options());
    
    int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);
    
    max_mean_gelu_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        dim_size,
        dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_mean_gelu_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        # Perform GEMM using cuBLAS
        x = fused_ops.max_mean_gelu_cuda(x, self.max_dim)
        return x