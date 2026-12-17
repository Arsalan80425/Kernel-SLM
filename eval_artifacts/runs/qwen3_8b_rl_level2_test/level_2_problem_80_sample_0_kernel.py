import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + max + mean subtraction + GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void max_sub_mean_gelu_kernel(
    const float* input,
    float* output,
    int batch_size,
    int out_features,
    int max_dim,
    int num_elements_per_block
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int b = idx / out_features;
    int f = idx % out_features;

    float max_val = -INFINITY;
    for (int i = 0; i < num_elements_per_block; ++i) {
        int linear_idx = b * out_features + f + i * out_features;
        max_val = fmaxf(max_val, input[linear_idx]);
    }

    float sum = 0.0f;
    for (int i = 0; i < num_elements_per_block; ++i) {
        int linear_idx = b * out_features + f + i * out_features;
        sum += input[linear_idx];
    }
    float mean = sum / num_elements_per_block;

    float val = max_val - mean;
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    output[idx] = gelu;
}

torch::Tensor fused_gemm_max_sub_mean_gelu_cuda(torch::Tensor x, c10::optional<torch::Tensor> weight_opt, c10::optional<torch::Tensor> bias_opt, int max_dim, int out_features) {
    TORCH_CHECK(weight_opt.has_value(), "Weight tensor is required");
    TORCH_CHECK(bias_opt.has_value(), "Bias tensor is required");

    auto weight = weight_opt.value();
    auto bias = bias_opt.value();
    TORCH_CHECK(weight.sizes() == torch::TensorShape({out_features, x.size(1)}), "Weight shape mismatch");
    TORCH_CHECK(bias.sizes() == torch::TensorShape({out_features}), "Bias shape mismatch");

    auto output = torch::empty({x.size(0), out_features}, x.options());

    int num_elements_per_block = max_dim;

    const int block_size = 256;
    const int num_blocks = (x.size(0) * out_features + block_size - 1) / block_size;

    max_sub_mean_gelu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        x.size(0),
        out_features,
        max_dim,
        num_elements_per_block
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_max_sub_mean_gelu_cuda(torch::Tensor x, c10::optional<torch::Tensor> weight_opt, c10::optional<torch::Tensor> bias_opt, int max_dim, int out_features);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_max_sub_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        return fused_ops.fused_gemm_max_sub_mean_gelu_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.max_dim,
            self.gemm.out_features
        )