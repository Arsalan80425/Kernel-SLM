import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batchnorm, bias, division, and Swish activation
source = """
#include <torch/extension.h>

__global__ void fused_bn_bias_div_swish_kernel(
    const float* input,
    float* output,
    const float* affine_weight,
    const float* affine_bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float divide_value,
    int M,
    int N,
    int K,
    float* save_mean,
    float* save_var,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int row = idx / N;
    int col = idx % N;

    float x = input[idx];

    // BN parameters
    float mean = running_mean[row];
    float var = running_var[row];
    float inv_std = rsqrtf(var + eps);

    // Affine parameters
    float affine_w = affine_weight[row];
    float affine_b = affine_bias[row];

    // BN computation
    float normalized = (x - mean) * inv_std;
    normalized = affine_w * normalized + affine_b;

    // Add bias and divide
    normalized += affine_b;
    normalized /= divide_value;

    // Swish activation
    float swish = normalized * (1.0f / (1.0f + expf(-normalized)));

    output[idx] = swish;
}

torch::Tensor fused_bn_bias_div_swish_cuda(
    torch::Tensor input,
    torch::Tensor affine_weight,
    torch::Tensor affine_bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float divide_value
) {
    auto output = torch::empty_like(input);
    int M = input.size(0);
    int N = input.size(1);
    int K = input.size(2);
    int num_elements = M * N;

    const float* affine_weight_ptr = affine_weight.const_data_ptr<float>();
    const float* affine_bias_ptr = affine_bias.const_data_ptr<float>();
    const float* running_mean_ptr = running_mean.const_data_ptr<float>();
    const float* running_var_ptr = running_var.const_data_ptr<float>();

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_bn_bias_div_swish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        affine_weight_ptr,
        affine_bias_ptr,
        running_mean_ptr,
        running_var_ptr,
        eps,
        divide_value,
        M,
        N,
        K,
        nullptr,
        nullptr,
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_bias_div_swish_cuda(
    torch::Tensor input,
    torch::Tensor affine_weight,
    torch::Tensor affine_bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float divide_value
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_bias_div_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value

    def forward(self, x):
        return fused_ops.fused_bn_bias_div_swish_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.divide_value
        )