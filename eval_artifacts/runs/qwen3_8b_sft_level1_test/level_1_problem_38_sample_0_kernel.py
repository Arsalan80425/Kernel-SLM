import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for L1 normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void l1_normalization_kernel(const float* input, float* output, int dim) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;

    // Compute sum of absolute values for this batch
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += fabsf(input[batch_idx * dim + i]);
    }

    // Warp-level reduction
    sum = warp_reduce_sum(sum);

    __shared__ float shared_sum[32];
    if (tid < 32) {
        shared_sum[tid] = sum;
    }
    __syncthreads();

    // Block-level reduction
    if (tid == 0) {
        float total_sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            total_sum += shared_sum[i];
        }
        total_sum /= dim;
        shared_sum[0] = total_sum;
    }
    __syncthreads();

    // Write normalized value if in first warp
    if (tid == 0) {
        output[batch_idx * dim + i] = input[batch_idx * dim + i] / shared_sum[0];
    }
}

torch::Tensor l1_normalization_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = batch_size;

    l1_normalization_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalization_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_norm_cuda = load_inline(
    name='l1_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalization_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_norm_cuda.l1_normalization_cuda(x)