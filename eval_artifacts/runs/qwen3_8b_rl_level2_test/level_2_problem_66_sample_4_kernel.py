import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, dropout, and softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float* output, int batch_size, int in_features, int out_features, float dropout_p, int num_blocks, int threads_per_block) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const float* row = input + idx * in_features;
    float* out_row = output + idx * out_features;

    // Matrix multiplication with bias
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        sum += row[i] * weight[i * out_features];
    }
    sum += bias[0];

    // Apply dropout
    float scale = 1.0f;
    if (dropout_p > 0.0f) {
        float p = dropout_p;
        float inv_p = 1.0f / (1.0f - p);
        scale = inv_p;
        if (curand_uniform(&local_state) > p) {
            sum = 0.0f;
        } else {
            sum *= scale;
        }
    }

    // Softmax
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        out_row[i] = sum * weight[i * out_features];
        max_val = fmaxf(max_val, out_row[i]);
    }
    __shared__ float smax;
    if (threadIdx.x == 0) smax = max_val;
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum_exp += expf(out_row[i] - smax);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        sum_exp = expf(sum_exp);
        smax = max_val;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        out_row[i] = expf(out_row[i] - smax) / sum_exp;
    }
}

torch::Tensor fused_matmul_dropout_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int threads_per_block = 256;
    int num_blocks = (batch_size + threads_per_block - 1) / threads_per_block;

    fused_kernel<<<num_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        dropout_p,
        num_blocks,
        threads_per_block
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float dropout_p);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_dropout_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_matmul_dropout_softmax_cuda(
            x, 
            self.matmul.weight, 
            self.matmul.bias, 
            self.dropout.p
        )