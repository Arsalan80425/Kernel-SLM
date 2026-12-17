import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int batch_size, int dim1, int dim2, int dim1_stride, int dim2_stride) {
    int batch = blockIdx.x / dim2;
    int j = blockIdx.x % dim2;

    int tid = threadIdx.x;
    int num_elements = dim1;

    float max_val = -INFINITY;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        int idx = batch * dim1_stride * dim2_stride + i * dim2_stride + j;
        max_val = fmaxf(max_val, input[idx]);
    }

    __shared__ float shared_max[256];
    shared_max[tid] = max_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[batch * dim2 + j] = shared_max[0];
    }
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);

    int dim1_stride = 1;
    int dim2_stride = dim1;

    int total_blocks = batch_size * dim2;
    int block_size = 256;

    torch::Tensor output = torch::empty({batch_size, dim2}, input.options());

    max_reduction_kernel<<<total_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim1,
        dim2,
        dim1_stride,
        dim2_stride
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