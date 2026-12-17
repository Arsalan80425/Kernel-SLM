import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* x, const float* y, float* out, 
                                 int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;
    int b = idx / out_features;
    int i = idx % out_features;
    if (b >= batch_size || i >= out_features) return;

    float x_val = x[b * out_features + i];
    float y_val = y[b * out_features + i];
    out[idx] = (x_val + y_val) * y_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(),
        x.size(0), x.size(1)
    );
    return out;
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
        return fused_ops.fused_ops_cuda(x, y)