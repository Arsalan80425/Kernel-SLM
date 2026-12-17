import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for fused GEMM + scaling + batchnorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_scale_bn_kernel(
    const float* weight, const float* bias,
    const float* x, const float* scale,
    float* output, const float* bn_weight, const float* bn_bias,
    float eps, int M, int K, int N) {
    
    extern __shared__ float sdata[];
    
    // Load weight and bias into shared memory
    int tid = threadIdx.x;
    if (tid < K) {
        sdata[tid] = weight[tid];
    } else {
        sdata[tid] = 0.0f;
    }
    if (tid == 0) {
        sdata[K] = bias[0];
    }
    __syncthreads();
    
    // Compute matrix multiplication and accumulation
    float sum = 0.0f;
    for (int i = tid; i < M; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += x[i*K + k] * sdata[k];
        }
        acc += sdata[K];
        sum += acc * scale[i];
    }
    
    // Compute mean and variance
    float mean = sum / M;
    float variance = 0.0f;
    for (int i = tid; i < M; i += blockDim.x) {
        float val = (scale[i] * (sum - mean)) / M;
        variance += val * val;
    }
    variance = variance / M;
    
    // Compute batchnorm parameters
    float inv_std = rsqrtf(variance + eps);
    float bn_scale = inv_std * bn_weight[0];
    float bn_shift = bn_bias[0] - mean * bn_weight[0];
    
    // Apply batchnorm and write output
    for (int i = tid; i < M; i += blockDim.x) {
        float val = (scale[i] * (sum - mean)) * inv_std * bn_scale + bn_shift;
        output[i*N] = val;
    }
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor x, torch::Tensor scale,
    torch::Tensor bn_weight, torch::Tensor bn_bias, float eps) {
    
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, x.options());
    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    size_t shared_mem = (K + 1) * sizeof(float);
    
    fused_gemm_scale_bn_kernel<<<grid_size, block_size, shared_mem>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        x.data_ptr<float>(), scale.data_ptr<float>(),
        output.data_ptr<float>(), bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        eps, M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor x, torch::Tensor scale,
    torch::Tensor bn_weight, torch::Tensor bn_bias, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_scale_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_scale_bn_cuda(
            self.gemm.weight, self.gemm.bias,
            x, self.scale,
            self.bn.weight, self.bn.bias,
            self.bn.eps
        )