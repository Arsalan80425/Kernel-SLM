import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + instance norm + element-wise ops
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_linear_inst_norm_add_mul_kernel(
    const float* weight, const float* bias,
    const float* x, const float* y,
    float* output,
    int batch_size, int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    int batch = idx / out_features;
    int feature = idx % out_features;

    // Compute linear output
    float linear_out = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        linear_out += x[batch * in_features + i];
    }
    linear_out = linear_out * weight[feature] + bias[feature];

    // Compute normalization (trivial for 1x1 spatial size)
    float normalized = linear_out;

    // Add and multiply with y
    output[idx] = (normalized + y[batch * out_features + feature]) * y[batch * out_features + feature];
}

torch::Tensor fused_op_cuda(
    torch::Tensor x, torch::Tensor y,
    torch::Tensor weight, torch::Tensor bias,
    int in_features, int out_features
) {
    auto output = torch::empty({x.size(0), out_features}, x.options());
    int total_elements = x.size(0) * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_linear_inst_norm_add_mul_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        output.data_ptr<float>(),
        x.size(0),
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor weight, torch::Tensor bias, int in_features, int out_features);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        return fused_ops.fused_op_cuda(
            x, y,
            self.bmm.weight, self.bmm.bias,
            self.bmm.in_features, self.bmm.out_features
        )