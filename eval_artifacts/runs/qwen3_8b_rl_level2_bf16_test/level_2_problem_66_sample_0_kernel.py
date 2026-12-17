import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, dropout, and softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_matmul_dropout_softmax_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float* dropout_mask,
    float dropout_p,
    int batch_size,
    int in_features,
    int out_features) {
    int batch_idx = blockIdx.x;
    int feature_idx = threadIdx.x;

    if (batch_idx >= batch_size || feature_idx >= out_features) return;

    // Compute matmul and bias
    float val = 0.0f;
    for (int k = 0; k < in_features; ++k) {
        val += input[batch_idx * in_features + k] * weight[k * out_features + feature_idx];
    }
    val += bias[feature_idx];

    // Apply dropout
    float mask = (threadIdx.x == 0) ? (1.0f - dropout_p) : 0.0f;
    val *= mask;

    // Softmax
    const float* input_ptr = output;
    float max_val = -INFINITY;
    for (int i = 0; i < out_features; ++i) {
        max_val = fmaxf(max_val, input_ptr[batch_idx * out_features + i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < out_features; ++i) {
        sum += expf(input_ptr[batch_idx * out_features + i] - max_val);
    }
    output[batch_idx * out_features + feature_idx] = expf(val - max_val) / sum;
}

torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float dropout_p,
    int batch_size,
    int in_features,
    int out_features) {
    auto output = torch::empty({batch_size, out_features}, input.options());
    auto dropout_mask = torch::empty({batch_size, out_features}, input.options());
    int grid_size = batch_size;
    int block_size = out_features;

    fused_matmul_dropout_softmax_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        dropout_mask.mutable_data_ptr<float>(),
        dropout_p,
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float dropout_p,
    int batch_size,
    int in_features,
    int out_features);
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
            self.dropout.p,
            x.size(0),
            x.size(1),
            self.matmul.out_features
        )