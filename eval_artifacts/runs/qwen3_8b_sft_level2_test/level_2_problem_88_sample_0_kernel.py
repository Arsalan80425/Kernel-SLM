import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GroupNorm + Swish + Multiply
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void group_norm_swish_multiply_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int G,
    int C_per_group
) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c_start = g * C_per_group;
    int c_end = (g + 1) * C_per_group;
    int total_elements = (c_end - c_start) * H * W;
    int tid = threadIdx.x;

    if (n >= N || g >= G) return;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < total_elements; i += blockDim.x) {
        int c = c_start + (i / (H * W));
        int hw = i % (H * W);
        float val = input[((n * C + c) * H + hw / W) * W + hw % W];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / total_elements;
    float var = sum_sq / total_elements - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    for (int i = tid; i < total_elements; i += blockDim.x) {
        int c = c_start + (i / (H * W));
        int hw = i % (H * W);
        float val = input[((n * C + c) * H + hw / W) * W + hw % W];
        float norm = (val - mean) * inv_std;
        float x = norm * gamma[c] + beta[c];
        float swish = x * tanhf(x * 0.5f);
        output[((n * C + c) * H + hw / W) * W + hw % W] = swish * gamma[c];
    }
}

torch::Tensor group_norm_swish_multiply_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int N,
    int C,
    int H,
    int W,
    int G
) {
    int C_per_group = C / G;
    int num_blocks = N * G;
    int threads = 256;
    auto output = torch::empty_like(input);
    
    dim3 grid(num_blocks, 1);
    dim3 block(threads);
    
    group_norm_swish_multiply_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W, G, C_per_group
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_swish_multiply_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int N, int C, int H, int W, int G);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_swish_multiply_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)) 

    def forward(self, x):
        x = fused_ops.group_norm_swish_multiply_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            x.size(0),
            self.gemm.out_features,
            self.gemm.out_features // self.group_norm.num_groups,
            1
        )
        return x