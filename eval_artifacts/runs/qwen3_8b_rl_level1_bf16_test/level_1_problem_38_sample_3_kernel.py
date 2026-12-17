import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_normalization_kernel(const float* input, float* output, int dim, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* row = input + batch_idx * dim;
    float sum = 0.0f;

    // Compute sum of absolute values using warp shuffle
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += fabsf(row[i]);
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (wid == 0) ? sum : 0.0f;
    __syncthreads();

    if (lane == 0) {
        sum = (wid == 0) ? shared_sum[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        shared_sum[0] = sum;
    }
    __syncthreads();

    float inv_sum = (sum > 0.0f) ? 1.0f / shared_sum[0] : 0.0f;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        output[batch_idx * dim + i] = row[i] * inv_sum;
    }
}

torch::Tensor l1_normalization_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    auto output = torch::empty_like(input);
    const int block_size = 256;
    l1_normalization_kernel<<<batch_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        dim,
        batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalization_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_normalization = load_inline(
    name='l1_normalization',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalization_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_normalization.l1_normalization_cuda(x)