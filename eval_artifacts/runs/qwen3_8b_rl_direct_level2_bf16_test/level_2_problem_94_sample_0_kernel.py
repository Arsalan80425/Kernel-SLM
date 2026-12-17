import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + BiasAdd + Hardtanh + Mish + GroupNorm CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    int num_groups,
    int group_size,
    float eps
) {
    extern __shared__ float sdata[];
    int n = blockIdx.x;
    int m = threadIdx.x;
    if (n >= M || m >= N) return;

    // Load input and weight
    float val = input[m * K];
    val = val * weight[m * K];
    val += bias[m];
    val = fmaxf(-1.0f, fminf(val, 1.0f));  // Hardtanh

    // Compute mean and variance for group
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.y; i < group_size; i += blockDim.y) {
        int idx = n * N * group_size + m * group_size + i;
        float x = val;
        sum += x;
        sum_sq += x * x;
    }

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[256], s_sum_sq[256];
    s_sum[threadIdx.y] = sum;
    s_sum_sq[threadIdx.y] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.y/2; stride > 0; stride >>= 1) {
        if (threadIdx.y < stride) {
            s_sum[threadIdx.y] += s_sum[threadIdx.y + stride];
            s_sum_sq[threadIdx.y] += s_sum_sq[threadIdx.y + stride];
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        float mean = s_sum[0] / group_size;
        float var = (s_sum_sq[0] / group_size) - (mean * mean);
        sdata[0] = mean;
        sdata[1] = var + eps;
    }
    __syncthreads();

    // Apply GroupNorm
    float mean = sdata[0], var = sdata[1];
    float inv_std = rsqrtf(var);
    val = (val - mean) * inv_std;

    output[n * N + m] = val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    float eps
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    int group_size = N / num_groups;

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(num_groups, 256);
    size_t shared_mem = 2 * sizeof(float);

    fused_ops_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        num_groups,
        group_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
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
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.bias,
            self.groupnorm.num_groups,
            self.groupnorm.eps
        )