import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_normalize_kernel(const float* input, float* output, int B, int D, int S) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * S) return;

    int b = tid / S;
    int s = tid % S;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        sum += fabsf(input[b * D * S + d * S + s]);
    }

    float mean = sum / D;
    for (int d = 0; d < D; ++d) {
        output[b * D * S + d * S + s] = input[b * D * S + d * S + s] / mean;
    }
}

torch::Tensor l1_normalize_cuda(torch::Tensor input) {
    int B = input.size(0);
    int D = input.size(1);
    int S = input.numel() / (B * D);

    auto output = torch::empty_like(input);
    int num_elements = B * S;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    l1_normalize_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B,
        D,
        S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalize_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_normalize = load_inline(
    name='l1_normalize',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalize_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_normalize.l1_normalize_cuda(x)