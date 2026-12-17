import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused softmax
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float* input, float* output, int dim) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    // Compute max and sum_exp using grid-stride loop
    for (int i = tid; i < dim; i += stride) {
        float val = input[row * dim + i];
        max_val = fmaxf(max_val, val);
        sum_exp += expf(val - max_val);
    }

    // Block-wide reduction for max and sum_exp
    __shared__ float shared_max[256];
    __shared__ float shared_sum[256];

    shared_max[tid] = max_val;
    shared_sum[tid] = sum_exp;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_max[0] = fmaxf(shared_max[0], shared_max[1]);
        shared_sum[0] += shared_sum[1];
    }
    __syncthreads();

    // Compute softmax
    for (int i = tid; i < dim; i += stride) {
        float val = input[row * dim + i];
        output[row * dim + i] = expf(val - shared_max[0]) / shared_sum[0];
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    const int batch_size = input.size(0);
    const int dim_size = input.size(dim);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = batch_size;
    
    softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
softmax_cuda = load_inline(
    name='softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_cuda.softmax_cuda(x, 1)