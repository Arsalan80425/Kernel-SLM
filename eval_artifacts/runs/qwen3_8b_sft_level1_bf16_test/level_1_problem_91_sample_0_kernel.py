import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void fused_cumsum_flip_kernel(const float *input, float *output, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int total_elements = size;
    int64_t stride = 1;
    for (int i = dim; i > 0; --i) stride *= input.size(i);
    for (int i = dim; i < input.dim(); ++i) stride *= input.size(i);

    float sum = 0.0f;
    for (int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
        int64_t pos = i;
        for (int d = 0; d < dim; ++d) {
            pos /= input.size(d);
            pos %= input.size(d);
        }
        float val = input[pos];
        sum += val;
        output[i] = sum;
    }
}

torch::Tensor fused_cumsum_flip_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    int64_t block_size = 256;
    int64_t grid_size = (total_elements + block_size - 1) / block_size;
    fused_cumsum_flip_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total_elements,
        dim
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_cumsum_flip_cuda(torch::Tensor input, int dim);
"""

fused_cumsum_flip = load_inline(
    name='fused_cumsum_flip',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cumsum_flip_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return fused_cumsum_flip.fused_cumsum_flip_cuda(x, self.dim)