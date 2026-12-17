import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t* strides = new int64_t[dim_size];
    strides[dim_size - 1] = 1;
    for (int i = dim_size - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * input_shape[i];
    }

    int64_t pos = idx;
    float sum = 0.0f;
    for (int i = 0; i < dim_size; ++i) {
        int64_t d = pos / strides[i];
        pos = pos % strides[i];
        if (d == 0) {
            sum = 0.0f;
        } else {
            sum += x[idx] * mask[idx];
        }
        idx += strides[i];
    }
    output[idx] = sum;
    delete[] strides;
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    auto output = torch::empty_like(x);
    int64_t total_elements = x.numel();
    int64_t dim_size = x.size(dim);
    int64_t input_shape[] = {x.size(0), x.size(1), x.size(2), x.size(3), x.size(4), x.size(5), x.size(6), x.size(7)};
    for (int i = 0; i < dim; ++i) {
        input_shape[i] = x.size(i);
    }
    for (int i = dim + 1; i < x.dim(); ++i) {
        input_shape[i] = x.size(i);
    }

    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    masked_cumsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mask.data_ptr<bool>(), output.data_ptr<float>(), dim_size, total_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim);
"""

# Load the CUDA extension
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