import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + Bias + Hardtanh + Mish + GroupNorm CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void mish_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float softplus = logf(1.0f + expf(x));
        float tanh_val = tanhf(softplus);
        output[idx] = x * tanh_val;
    }
}

__global__ void hardtanh_kernel(const float* input, float* output, int size, float min_val, float max_val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

__global__ void groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, int N, int C, int H, int W, int G, float eps) {
    const int n = blockIdx.x;
    const int g = blockIdx.y;
    const int c_start = g * C / G;
    const int c_end = (g + 1) * C / G;

    const float* group_input = input + n * C * H * W + c_start * H * W;
    float* group_output = output + n * C * H * W + c_start * H * W;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        sum += group_input[i];
    }
    sum = block_reduce_sum(sum);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        sum_sq += group_input[i] * group_input[i];
    }
    sum_sq = block_reduce_sum(sum_sq);

    const float mean = sum / (H * W);
    const float var = (sum_sq / (H * W)) - (mean * mean);
    const float inv_std = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        const int c = c_start + (i / W);
        const int hw = i % W;
        const float val = (group_input[i] - mean) * inv_std;
        group_output[i] = val * gamma[c] + beta[c];
    }
}

torch::Tensor mish_cuda(torch::Tensor input) {
    const int size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    torch::Tensor output = torch::empty_like(input);
    mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor hardtanh_cuda(torch::Tensor input, float min_val, float max_val) {
    const int size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    torch::Tensor output = torch::empty_like(input);
    hardtanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, min_val, max_val);
    return output;
}

torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int G = num_groups;

    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = (N * G + block_size - 1) / block_size;

    groupnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    torch::Tensor output = torch::empty({M, N}, x.options());

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc, &beta,
                   output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor hardtanh_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor mish_cuda(torch::Tensor input);
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'hardtanh_cuda', 'mish_cuda', 'groupnorm_cuda'],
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
        x = fused_ops.linear_cuda(x, self.gemm.weight, self.gemm.bias)
        x = x + self.bias
        x = fused_ops.hardtanh_cuda(x, self.hardtanh.min_val, self.hardtanh.max_val)
        x = fused_ops.mish_cuda(x)
        x = fused_ops.groupnorm_cuda(x, self.groupnorm.weight, self.groupnorm.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        return x