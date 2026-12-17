import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Mish-Mish CUDA kernel
source = """
#include <torch/extension.h>

__global__ void mish_mish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float softplus = logf(1.0f + expf(x));
        float tanh_val = tanhf(softplus);
        float mish = x * tanh_val;
        output[idx] = mish;
    }
}

torch::Tensor mish_mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    mish_mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor mish_mish_cuda(torch::Tensor input);
"""

# Load the CUDA extension
mish_mish_extension = load_inline(
    name='mish_mish_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        x = mish_mish_extension.mish_mish_cuda(x)
        return x