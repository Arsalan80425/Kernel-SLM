import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, maxpool, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int kernel_size,
    float scale_factor
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    // Matrix multiplication with bias
    float* matmul_output = output + batch_idx * out_features;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float sum = 0.0f;
        for (int k = threadIdx.y; k < in_features; k += blockDim.y) {
            int weight_idx = i * in_features + k;
            sum += input[batch_idx * in_features + k] * weight[weight_idx];
        }
        sum += bias[i];
        matmul_output[i] = sum;
    }

    // Max pooling with kernel_size=2
    float* maxpool_output = matmul_output;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float max_val = -INFINITY;
        for (int j = threadIdx.y; j < 2; j += blockDim.y) {
            int idx = i * 2 + j;
            if (idx < out_features) {
                max_val = fmaxf(max_val, maxpool_output[idx]);
            }
        }
        maxpool_output[i] = max_val;
    }

    // Sum reduction
    float sum = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum += maxpool_output[i];
    }
    sum *= scale_factor;
    atomicAdd(matmul_output, sum);
}

torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(256, 256);

    fused_matmul_maxpool_sum_scale_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float scale_factor
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_maxpool_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_maxpool_sum_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.max_pool.kernel_size[0],
            self.scale_factor
        )