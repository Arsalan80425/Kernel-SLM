import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for argmax
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, int* output, int batch_size, int dim1, int dim2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = idx / dim2;
    int d2 = idx % dim2;
    if (batch >= batch_size || d2 >= dim2) return;

    int max_val = -INFINITY;
    int max_idx = 0;
    for (int i = threadIdx.x; i < dim1; i += blockDim.x) {
        int pos = batch * dim1 * dim2 + i * dim2 + d2;
        float val = input[pos];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    __shared__ float shared_max[256];
    __shared__ int shared_idx[256];

    shared_max[threadIdx.x] = max_val;
    shared_idx[threadIdx.x] = max_idx;

    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (shared_max[threadIdx.x + stride] > shared_max[threadIdx.x]) {
                shared_max[threadIdx.x] = shared_max[threadIdx.x + stride];
                shared_idx[threadIdx.x] = shared_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx] = shared_idx[0];
    }
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    auto output = torch::empty({batch_size, dim2}, input.options().dtype(torch::kInt32));
    int num_elements = batch_size * dim2;
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    argmax_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<int>(),
        batch_size,
        dim1,
        dim2
    );
    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmax_ext = load_inline(
    name='argmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax_ext.argmax_cuda(x, self.dim)