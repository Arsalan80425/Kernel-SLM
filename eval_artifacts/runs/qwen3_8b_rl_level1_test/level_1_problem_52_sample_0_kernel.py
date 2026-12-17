import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for argmin along dim=1
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, int* output, int batch_size, int dim1, int dim2) {
    int batch = blockIdx.x;
    if (batch >= batch_size) return;

    int elements_per_batch = dim1 * dim2;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    float min_val = INFINITY;
    int min_idx = -1;

    for (int i = tid; i < elements_per_batch; i += total_threads) {
        int row = i / dim2;
        int col = i % dim2;
        float val = input[batch * elements_per_batch + row * dim2 + col];
        if (val < min_val) {
            min_val = val;
            min_idx = row;
        }
    }

    // Warp reduction to find min across threads
    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            if (min_idx == -1 || min_val < __ldg(&min_val + offset) || 
                (min_val == __ldg(&min_val + offset) && min_idx > __ldg(&min_idx + offset))) {
                min_val = __ldg(&min_val + offset);
                min_idx = __ldg(&min_idx + offset);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[batch] = min_idx;
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "argmin_cuda only supports dim=1");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    auto output = torch::empty({batch_size}, input.options());
    int block_size = 256;
    argmin_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        batch_size,
        dim1,
        dim2
    );
    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_cuda = load_inline(
    name='argmin_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_cuda.argmin_cuda(x, self.dim)