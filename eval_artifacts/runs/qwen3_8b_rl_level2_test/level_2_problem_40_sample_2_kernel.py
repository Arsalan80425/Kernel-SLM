import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, scaling, and addition
source = """
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int in_features, int out_features,
    float scaling_factor, int batch_size
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int elements_per_thread = (out_features + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < out_features; i += blockDim.x) {
        int idx = i * in_features;
        float val = 0.0f;
        for (int j = 0; j < in_features; ++j) {
            val += input[batch_idx * in_features + j] * weight[idx + j];
        }
        val += bias[i];
        sum += val;
    }

    __shared__ float shared[256];
    shared[tid] = sum * scaling_factor;
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < elements_per_thread; ++i) {
            int idx = i * in_features;
            float val = 0.0f;
            for (int j = 0; j < in_features; ++j) {
                val += input[batch_idx * in_features + j] * weight[idx + j];
            }
            val += bias[i];
            shared[i] = val;
        }
    }
    __syncthreads();

    if (tid < elements_per_thread) {
        int idx = tid * in_features;
        float val = 0.0f;
        for (int j = 0; j < in_features; ++j) {
            val += input[batch_idx * in_features + j] * weight[idx + j];
        }
        val += bias[tid];
        output[batch_idx * out_features + tid] = val + shared[tid];
    }
}

torch::Tensor fused_matmul_scale_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scaling_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int block_size = 256;
    fused_matmul_scale_add_kernel<<<batch_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features, out_features,
        scaling_factor, batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            x, self.matmul.weight, self.matmul.bias, self.scaling_factor
        )