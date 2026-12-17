import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Mish + Mish activation
source = """
#include <torch/extension.h>

__global__ void mish_mish_kernel(const float* input, float* output, int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    int batch = idx / out_features;
    int out_idx = idx % out_features;
    float x = input[batch * in_features + out_idx];

    // First Mish
    float softplus = logf(1.0f + expf(x));
    float mish1 = x * tanhf(softplus);

    // Second Mish
    float softplus2 = logf(1.0f + expf(mish1));
    float mish2 = mish1 * tanhf(softplus2);

    output[idx] = mish2;
}

torch::Tensor fused_mish_mish_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = input.size(1); // Assuming input is (B, F)

    auto output = torch::empty_like(input);
    int total_elements = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    mish_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_mish_mish_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_mish_mish = load_inline(
    name='fused_mish_mish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mish_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        return fused_mish_mish.fused_mish_mish_cuda(x)