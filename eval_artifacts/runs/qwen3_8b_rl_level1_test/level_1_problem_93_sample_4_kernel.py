import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const char* mask, float* out, int num_elements, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < num_elements; i += stride) {
        if (mask[batch_idx * num_elements + i]) {
            sum += x[batch_idx * num_elements + i];
            out[batch_idx * num_elements + i] = sum;
        } else {
            out[batch_idx * num_elements + i] = 0.0f;
        }
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported for this kernel");
    auto out = torch::empty_like(x);
    int num_elements = x.size(dim);
    int batch_size = x.numel() / num_elements;

    int block_size = 256;
    int grid_size = batch_size;

    masked_cumsum_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        mask.data_ptr<char>(),
        out.data_ptr<float>(),
        num_elements,
        batch_size
    );

    return out;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim);
"""

# Compile and load the CUDA extension
masked_cumsum = load_inline(
    name='masked_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['masked_cumsum_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return masked_cumsum.masked_cumsum_cuda(x, mask, self.dim)