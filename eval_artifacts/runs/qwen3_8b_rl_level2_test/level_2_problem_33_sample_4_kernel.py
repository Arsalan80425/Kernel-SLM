import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused scale + batch normalization
source = """
#include <torch/extension.h>

__global__ void fused_scale_bn_kernel(
    const float* input,
    const float* scale,
    float* output,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    int batch_size,
    int out_features
) {
    int feature_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Compute mean and variance for this feature
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = tid; i < batch_size; i += blockDim.x) {
        float val = input[feature_idx * batch_size + i] * scale[feature_idx];
        sum += val;
        sum_sq += val * val;
    }

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];
    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }

    float block_sum = s_sum[0];
    float block_sum_sq = s_sum_sq[0];

    float mean = block_sum / batch_size;
    float var = (block_sum_sq / batch_size) - (mean * mean);

    // Compute normalized value
    float inv_std = rsqrtf(var + eps);
    float normalized = (input[feature_idx * batch_size + tid] * scale[feature_idx] - mean) * inv_std;
    output[feature_idx * batch_size + tid] = normalized * gamma[feature_idx] + beta[feature_idx];
}

torch::Tensor fused_scale_bn_cuda(
    torch::Tensor input,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    int batch_size = input.size(0);
    int out_features = input.size(1);
    
    auto output = torch::empty_like(input);
    
    dim3 grid(out_features);
    dim3 block(256);
    
    fused_scale_bn_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        batch_size,
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_scale_bn_cuda(
    torch::Tensor input,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_scale_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = self.gemm(x)
        return fused_ops.fused_scale_bn_cuda(
            x,
            self.scale,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )