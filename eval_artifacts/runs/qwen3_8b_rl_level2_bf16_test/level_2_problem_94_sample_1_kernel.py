import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for optimized model operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>
#include <c10/util/Exception.h>

// Fused GEMM + Hardtanh + Mish kernel
__global__ void gemm_hardtanh_mish_kernel(
    const float* A, const float* B, const float* bias,
    float* output, int M, int K, int N) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col] + bias[col];
    }
    val = fmaxf(-1.0f, fminf(val, 1.0f));  // Hardtanh
    float softplus = log1pf(expf(val));
    output[row * N + col] = val * tanhf(softplus);  // Mish
}

torch::Tensor gemm_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto output = torch::empty({M, N}, A.options());
    
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    
    gemm_hardtanh_mish_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N
    );
    
    return output;
}

// GroupNorm kernel with warp reductions
__global__ void group_norm_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    int N, int C, int H, int W,
    int num_groups, float eps) {
    
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c = blockIdx.z;
    
    if (n >= N || g >= num_groups || c >= C) return;
    
    int group_size = C / num_groups;
    int start_c = g * group_size;
    int end_c = start_c + group_size;
    
    __shared__ float shm[32];  // Assuming 32 threads per block
    
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        int c_in = start_c + i % group_size;
        int h = i / group_size;
        int w = i % group_size;
        
        float val = input[((n * C + c_in) * H + h) * W + w];
        sum += val;
        sum_sq += val * val;
    }
    
    // Warp-level reduction for sum and sum_sq
    for (int s = blockDim.x/2; s>0; s>>=1) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, s);
    }
    
    if (threadIdx.x == 0) {
        float mean = sum / (H * W);
        float var = (sum_sq / (H * W)) - (mean * mean);
        shm[0] = mean;
        shm[1] = var + eps;
    }
    __syncthreads();
    
    float mean = shm[0];
    float inv_std = rsqrtf(shm[1]);
    
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        int c_in = start_c + i % group_size;
        int h = i / group_size;
        int w = i % group_size;
        
        int input_idx = ((n * C + c_in) * H + h) * W + w;
        int output_idx = ((n * num_groups + g) * C + c_in) * H * W + h * W + w;
        
        float val = (input[input_idx] - mean) * inv_std;
        val = val * gamma[c_in] + beta[c_in];
        output[output_idx] = val;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int num_groups = gamma.size(0);
    
    auto output = torch::empty_like(input);
    
    dim3 blocks(1, num_groups, C);
    dim3 grid(N, 1, 1);
    
    group_norm_kernel<<<grid, 32>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        N, C, H, W, num_groups, eps
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_hardtanh_mish_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        return fused_ops.gemm_hardtanh_mish_cuda(
            self.gemm.weight, self.gemm.bias,
            x, self.bias
        )  # Fused GEMM + BiasAdd + Hardtanh + Mish