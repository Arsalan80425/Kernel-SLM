import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, bias, Hardtanh, Mish, and GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_gemm_bias_hardtanh_mish_groupnorm_kernel(
    const float* A,
    const float* B,
    const float* bias,
    const float* gamma,
    const float* beta,
    float* output,
    int M,
    int K,
    int N,
    int group_size,
    int num_groups,
    float eps
) {
    int group_id = blockIdx.x / N;
    int n = blockIdx.x % N;
    int group_index = group_id * num_groups + n;

    int tid = threadIdx.x;
    int elements_per_thread = (group_size + tid) / blockDim.x;
    int start_idx = tid * elements_per_thread;
    int end_idx = start_idx + elements_per_thread;

    float sum_x = 0.0f;
    float sum_x2 = 0.0f;

    for (int i = start_idx; i < group_size; i += blockDim.x) {
        int idx = n * group_size + i;
        float val = output[idx];
        sum_x += val;
        sum_x2 += val * val;
    }

    __shared__ float s_sum_x, s_sum_x2;
    s_sum_x = sum_x;
    s_sum_x2 = sum_x2;
    __syncthreads();

    if (tid == 0) {
        float mean = s_sum_x / group_size;
        float var = (s_sum_x2 / group_size) - (mean * mean);
        s_sum_x = mean;
        s_sum_x2 = var + eps;
    }
    __syncthreads();

    float mean = s_sum_x;
    float inv_std = rsqrtf(s_sum_x2);

    for (int i = start_idx; i < group_size; i += blockDim.x) {
        int idx = n * group_size + i;
        float val = output[idx];
        val = (val - mean) * inv_std * gamma[n] + beta[n];
        val = fmaxf(fminf(val, 1.0f), -1.0f);
        val = val * (tanhf(log1pf(expf(val))));
        output[idx] = val;
    }
}

torch::Tensor fused_gemm_bias_hardtanh_mish_groupnorm_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int M,
    int K,
    int N,
    int group_size,
    int num_groups,
    float eps
) {
    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;
    fused_gemm_bias_hardtanh_mish_groupnorm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        group_size,
        num_groups,
        eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bias_hardtanh_mish_groupnorm_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int M,
    int K,
    int N,
    int group_size,
    int num_groups,
    float eps
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bias_hardtanh_mish_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        return fused_ops.fused_gemm_bias_hardtanh_mish_groupnorm_cuda(
            self.gemm.weight,
            self.gemm.bias,
            self.bias,
            self.groupnorm.weight,
            self.groupnorm.bias,
            x.size(0),
            x.size(1),
            self.groupnorm.num_channels,
            self.groupnorm.num_channels // self.groupnorm.num_groups,
            self.groupnorm.num_groups,
            self.groupnorm.eps
        )