import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LogSoftmax
source = """
#include <torch/extension.h>

__global__ void log_softmax_kernel(const float* input, float* output, int dim, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    for (int i = 0; i < size; ++i) {
        max_val = fmaxf(max_val, input[i]);
    }

    for (int i = 0; i < size; ++i) {
        float val = input[i] - max_val;
        sum_exp += expf(val);
    }

    float log_sum = logf(sum_exp);
    output[idx] = log_sum - max_val;
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    log_softmax_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, size);
    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
log_softmax_cuda = load_inline(
    name='log_softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax_cuda.log_softmax_cuda(x, self.dim)