import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduction_kernel(const float* input, float* output, int N, int D, int H, int W, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int batch = idx / (H * W);
    int remainder = idx % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float max_val = -INFINITY;

    switch (dim) {
        case 1:
            for (int d = 0; d < D; ++d) {
                int input_idx = batch * (D * H * W) + d * H * W + h * W + w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
            break;
        default:
            max_val = input[idx];
    }

    output[idx] = max_val;
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int D = input.size(dim);
    int H = input.size(1);
    int W = input.size(2);

    auto output = torch::empty({N, H, W}, input.options());
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, D, H, W, dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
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