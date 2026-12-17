import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, BatchNorm, Scale, and Softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_scale_kernel(const float* A, const float* B, float* C, const float* scale, float* mean, float* inv_var, int M, int K, int N, float eps) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int i = col; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B[i * N + col];
    }

    sdata[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mean_val = mean[row];
        float inv_var_val = inv_var[row];
        float scaled_sum = (sdata[0] - mean_val) * inv_var_val * scale[row];
        C[row * N + col] = scaled_sum;
    }
}

torch::Tensor fused_gemm_bn_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor mean, torch::Tensor inv_var, int M, int K, int N) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D tensors");
    TORCH_CHECK(A.size(1) == K, "A's second dimension must match B's first dimension");
    TORCH_CHECK(B.size(1) == N, "B's second dimension must match the desired output columns");

    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = block_size * sizeof(float);

    fused_gemm_bn_scale_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scale.data_ptr<float>(),
        mean.data_ptr<float>(),
        inv_var.data_ptr<float>(),
        M, K, N, 1e-5f
    );

    return C;
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    int B = x.size(0);
    int D = x.size(1);
    auto output = torch::empty_like(x);
    
    const float* input = x.data_ptr<float>();
    float* output_data = output.data_ptr<float>();
    const int block_size = 256;
    const int grid_size = B;

    softmax_kernel<<<grid_size, block_size>>>(
        input, output_data, D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor mean, torch::Tensor inv_var, int M, int K, int N);
torch::Tensor softmax_cuda(torch::Tensor x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_cuda', 'softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    def forward(self, x):
        x = fused_ops.fused_gemm_bn_scale_cuda(
            self.gemm.weight, self.gemm.bias,
            self.scale, self.bn.running_mean, self.bn.running_var,
            x.size(0), x.size(1), self.gemm.out_features
        )
        return fused_ops.softmax_cuda(x)