import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused max reduction CUDA kernel
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int N, int D1, int D2) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int tid = threadIdx.x;
    int elements_per_thread = (D1 + blockDim.x - 1) / blockDim.x;

    float max_val = -INFINITY;

    for (int i = tid; i < D1; i += blockDim.x) {
        for (int j = 0; j < elements_per_thread; ++j) {
            int input_idx = batch_idx * D1 * D2 + i * D2 + j;
            if (input_idx < N * D1 * D2) {
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Block-wide reduction
    __shared__ float shared[256];
    int lane = tid % 32;
    int wid = tid / 32;

    shared[lane] = max_val;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            max_val = fmaxf(max_val, shared[lane + s]);
        }
        __syncthreads();
        shared[lane] = max_val;
        __syncthreads();
    }

    if (lane == 0) {
        output[batch_idx] = shared[0];
    }
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");

    int N = input.size(0);
    int D1 = input.size(1);
    int D2 = input.size(2);

    auto output = torch::empty({N}, input.options());
    int block_size = 256;
    max_reduction_kernel<<<N, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, D1, D2
    );
    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduction = load_inline(
    name='max_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduction.max_reduction_cuda(x, self.dim)