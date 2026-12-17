import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_norm_kernel(const float* input, float* output, int B, int D) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= B) return;

    extern __shared__ float sdata[];
    float* shared_sum = sdata;

    int tid = threadIdx.x;
    int elements_per_thread = (D + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < D; i += blockDim.x) {
        int idx = batch_idx * D + i;
        sum += fabsf(input[idx]);
    }

    // Block reduction for sum
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_sum[0] = sum;
    }
    __syncthreads();

    float total_sum = shared_sum[0];
    float inv_sum = 1.0f / total_sum;

    for (int i = tid; i < D; i += blockDim.x) {
        int idx = batch_idx * D + i;
        output[idx] = input[idx] * inv_sum;
    }
}

torch::Tensor l1_norm_cuda(torch::Tensor input) {
    int B = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    size_t shared_mem_size = sizeof(float);
    
    l1_norm_kernel<<<B, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B,
        D
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor l1_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_norm_cuda = load_inline(
    name='l1_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_norm_cuda.l1_norm_cuda(x)