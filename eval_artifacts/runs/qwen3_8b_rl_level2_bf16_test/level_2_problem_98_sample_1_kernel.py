import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU, scaling, and max reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_scale_max_kernel(const float* input, float* output, int batch_size, int out_features, float scale_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float val = input[idx * out_features] * scale_factor;
        float gelu_val = val > 0.0f ? val : 0.0007978845608f * val * (1.0f + 0.044715f * val * val);
        output[idx] = fmaxf(gelu_val, -INFINITY);  // Ensure valid output
    }
}

torch::Tensor gelu_scale_max_cuda(torch::Tensor input, float scale_factor) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int out_features = input.size(1);
    int num_blocks = (batch_size + 255) / 256;
    gelu_scale_max_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features,
        scale_factor
    );
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_scale_max_cuda(torch::Tensor input, float scale_factor);
"""

# Load the CUDA extension
gelu_cuda = load_inline(
    name='gelu_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_scale_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.matmul(x)
        x = self.avg_pool(x.unsqueeze(1)).squeeze(1)
        x = gelu_cuda.gelu_scale_max_cuda(x, self.scale_factor)
        return x