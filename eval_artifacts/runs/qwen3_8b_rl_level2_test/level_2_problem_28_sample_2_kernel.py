import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused BMM, InstanceNorm, add, and multiply operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* x, const float* y, float* output, int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * out_features) {
        int b = idx / out_features;
        int f = idx % out_features;
        float val = x[b * out_features + f] + y[b][f];
        output[idx] = val * y[b][f];
    }
}

torch::Tensor fused_bmm_instance_norm_add_mul_cuda(torch::Tensor x, torch::Tensor y) {
    auto output = torch::empty_like(x);
    int batch_size = x.size(0);
    int out_features = x.size(1);
    int total_elements = batch_size * out_features;
    
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), batch_size, out_features);
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_bmm_instance_norm_add_mul_cuda(torch::Tensor x, torch::Tensor y);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bmm_instance_norm_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = self.bmm(x)
        x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        return fused_ops.fused_bmm_instance_norm_add_mul_cuda(x, y)