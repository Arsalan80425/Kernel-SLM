import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* x, const float* y, float* output,
    int batch_size, int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float sum = 0.0f;
    for (int i = 0; i < out_features; ++i) {
        int x_idx = idx * out_features + i;
        int y_idx = idx * out_features + i;
        float val = y[y_idx];
        sum += val * val;
    }

    float inv_sqrt_sum = rsqrtf(sum);
    for (int i = 0; i < out_features; ++i) {
        int x_idx = idx * out_features + i;
        int y_idx = idx * out_features + i;
        float val = y[y_idx];
        output[x_idx] = val * val * inv_sqrt_sum;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y) {
    int batch_size = x.size(0);
    int out_features = x.size(1);
    auto output = torch::empty_like(x);
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, out_features
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = self.bmm(x)
        x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        x = fused_ops.fused_ops_cuda(x, y)
        return x