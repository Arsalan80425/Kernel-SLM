import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Mish + Mish
source = """
#include <torch/extension.h>

__global__ void fused_mish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        // First Mish
        float hard_sigmoid = fmaxf(0.0f, x + 3.0f) / 6.0f;
        float mish1 = x * tanhf(hard_sigmoid);
        // Second Mish
        hard_sigmoid = fmaxf(0.0f, mish1 + 3.0f) / 6.0f;
        float mish2 = mish1 * tanhf(hard_sigmoid);
        output[idx] = mish2;
    }
}

torch::Tensor fused_mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    fused_mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_mish_cuda(torch::Tensor input);
"""

# Load CUDA extension
fused_mish = load_inline(
    name='fused_mish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mish_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        x = fused_mish.fused_mish_cuda(x)
        x = fused_mish.fused_mish_cuda(x)
        return x