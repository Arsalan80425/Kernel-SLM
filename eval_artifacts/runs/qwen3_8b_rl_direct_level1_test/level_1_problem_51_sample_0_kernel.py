import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused argmax reduction
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, float* output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float max_val = -INFINITY;
    int max_idx = 0;

    for (int i = idx; i < D; i += blockDim.x * gridDim.x) {
        float val = input[idx * D + i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported for this example");
    int N = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty(N, input.options());

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    argmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmax_extension = load_inline(
    name='argmax_extension',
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
        return argmax_extension.argmax_cuda(x, self.dim)