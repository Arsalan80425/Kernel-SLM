import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, instance norm, add, and multiply
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_kernel(const float* x, const float* y, float* output, 
                            const float* weight, const float* bias, 
                            const float* running_mean, const float* running_var,
                            float eps, float momentum, 
                            int in_features, int out_features, int batch_size) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    int total_elements = in_features * out_features;

    for (int i = tid; i < total_elements; i += stride) {
        int j = i / in_features;
        int k = i % in_features;

        // Linear layer: x * weight + bias
        float val = 0.0f;
        for (int l = 0; l < in_features; l++) {
            val += x[batch * in_features + l] * weight[l * out_features + j];
        }
        val += bias[j];

        // Instance normalization
        float mean = running_mean[j];
        float var = running_var[j];
        val = (val - mean) / sqrtf(var + eps);
        val = val * running_var[j] + running_mean[j]; // Re-normalize

        // Add and multiply with y
        val += y[batch * out_features + j];
        val *= y[batch * out_features + j];

        output[batch * out_features + j] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y, 
                            torch::Tensor weight, torch::Tensor bias,
                            torch::Tensor running_mean, torch::Tensor running_var,
                            float eps, float momentum) {
    int batch_size = x.size(0);
    int in_features = x.size(1);
    int out_features = y.size(1);

    auto output = torch::empty_like(y);
    int total_elements = in_features * out_features;

    dim3 grid(batch_size);
    dim3 block(256);

    fused_kernel<<<grid, block>>>(
        x.const_data_ptr<float>(),
        y.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        momentum,
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y, 
                            torch::Tensor weight, torch::Tensor bias,
                            torch::Tensor running_mean, torch::Tensor running_var,
                            float eps, float momentum);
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
        return fused_ops.fused_ops_cuda(
            x,
            y,
            self.bmm.weight,
            self.bmm.bias,
            self.instance_norm.running_mean,
            self.instance_norm.running_var,
            self.instance_norm.eps,
            self.instance_norm.momentum
        )