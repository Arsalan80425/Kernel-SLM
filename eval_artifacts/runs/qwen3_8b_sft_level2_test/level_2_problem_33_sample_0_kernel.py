import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and batch normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / 32;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(val);
}

__global__ void fused_gemm_bn_scale_kernel(
    const float* x, const float* weight, const float* bias,
    const float* scale, float* output,
    int batch_size, int in_features, int out_features,
    float eps,
    const float* running_mean, const float* running_var,
    const float* gamma, const float* beta
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    const int b = idx / out_features;
    const int f = idx % out_features;

    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += x[b * in_features + i] * weight[f * in_features + i];
    }
    const float linear_output = sum + bias[f];

    const float scaled_val = linear_output * scale[f];

    const float mean = running_mean[f];
    const float var = running_var[f];
    const float inv_std = rsqrtf(var + eps);

    const float normalized = (scaled_val - mean) * inv_std;
    const float final = normalized * gamma[f] + beta[f];

    output[idx] = final;
}

torch::Tensor fused_gemm_bn_scale_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale,
    int batch_size, int in_features, int out_features,
    float eps,
    torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor gamma, torch::Tensor beta
) {
    auto output = torch::empty({batch_size, out_features}, x.options());
    const int total_elements = batch_size * out_features;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_gemm_bn_scale_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        scale.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, in_features, out_features, eps,
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale,
    int batch_size, int in_features, int out_features,
    float eps,
    torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor gamma, torch::Tensor beta
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.scale,
            x.size(0), x.size(1), self.gemm.out_features,
            self.bn.eps,
            self.bn.running_mean, self.bn.running_var,
            self.bn.weight, self.bn.bias
        )