import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LogSoftmax
source = """
#include <torch/extension.h>

__global__ void log_softmax_kernel(const float* input, float* output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        int n = idx / D;
        int d = idx % D;
        float max_val = -INFINITY;
        for (int i = 0; i < D; ++i) {
            int idx_max = n * D + i;
            max_val = fmaxf(max_val, input[idx_max]);
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < D; ++i) {
            int idx_exp = n * D + i;
            sum_exp += expf(input[idx_exp] - max_val);
        }
        float log_sum = logf(sum_exp);
        output[idx] = input[idx] - max_val - log_sum;
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int N = input.size(dim);
    int D = input.numel() / N;
    int num_elements = N * D;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    log_softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
log_softmax_extension = load_inline(
    name='log_softmax_extension',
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
        return log_softmax_extension.log_softmax_cuda(x, self.dim)