```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for GEMM, GroupNorm, and Hardtanh
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

// Fused GEMM + bias kernel
__global__ void gemm_bias_kernel(const float* A, const float* B, float* C, const float* bias, int M, int K, int N) {
    extern __shared__ float sA[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    int k = threadIdx.y;
    if (k >= K) return;

    // Load A and B
    float a = A[row * K + k];
    float b = B[k * N + threadIdx.z];

    // Compute product and accumulate
    float val = a * b;
    __shared__ float s_val;
    s_val = val;
    __syncthreads();

    // Add bias
    val += bias[threadIdx.z];
    s_val += bias[threadIdx.z];
    __syncthreads();

    // Write result
    C[row * N + threadIdx.z] = s_val;
}

torch::Tensor gemm_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    dim3 threads(block_size, K, N);
    size_t shared_mem = K * N * sizeof(float);

    gemm_bias_kernel<<<grid_size, threads, shared_mem>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N
    );

    return C;
}

// Fused GroupNorm + Hardtanh kernel
__global__ void group_norm_hardtanh_kernel(const float* input, const float* gamma, const float* beta,
                                          float* output, int B, int C, int G, int H, float eps,
                                          float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * G * H) return;

    int b = idx / (G * H);
    int g = (idx / H) % G;
    int h = idx % H;

    int start = b * G * H + g * H + h;
    int end = start + H;
    float sum = 0.0f, sum_sq = 0.0f;

    for (int i = start; i < end; i += blockDim.x) {
        sum += input[i];
        sum_sq += input[i] * input[i];
    }

    float mean = sum / H;
    float var = sum_sq / H - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int i = start; i < end; i += blockDim.x) {
        float val = (input[i] - mean) * inv_std;
        val = val * gamma[g] + beta[g];
        val = fmaxf(min_val, fminf(val, max_val));
        output[i] = val;
    }
}

torch::Tensor group_norm_hardtanh_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                       int num_groups, float eps, float min_val, float max_val) {
    int B = input.size(0);
    int C = input.size(1);
    int G = num_groups;
    int H = C / G;

    auto output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = (B * G * H + block_size - 1) / block_size;

    group_norm_hardtanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, G, H, eps, min_val, max_val
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor group_norm_hardtanh_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps, float min_val, float max_val);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_bias_cuda', 'group_norm_hardtanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()