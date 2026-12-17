```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for optimized operations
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void hardtanh_mish_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        val = fmaxf(-1.0f, fminf(val, 1.0f));  // Hardtanh
        float temp = tanhf(val * tanhf(1.702f * val + 0.681f * val * val * val));
        output[idx] = val * temp;
    }
}

torch::Tensor hardtanh_mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    const int64_t size = input.numel();
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    hardtanh_mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor groupnorm_cuda(torch::Tensor x, int64_t num_groups, int64_t group_size, float eps, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.dim() == 2, "Input must be 2D tensor");
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    TORCH_CHECK(C % num_groups == 0, "Number of channels must be divisible by num_groups");
    const int64_t D = C / num_groups;

    auto output = torch::empty_like(x);
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    const int64_t block_size = 256;
    const int64_t num_blocks = B * num_groups;

    const float inv_group_size = 1.0f / group_size;
    const float sqrt_inv_var = rsqrtf(inv_group_size * eps);

    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();

    for (int64_t b = blockIdx.x; b < B; b += gridDim.x) {
        for (int64_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
            const int64_t c_start = g * D;
            const int64_t c_end = c_start + D;
            const int64_t start_idx = b * C + c_start;
            const int64_t end_idx = b * C + c_end;

            float max_val = -INFINITY;
            float sum_val = 0.0f;

            for (int64_t i = start_idx; i < end_idx; i += blockDim.y * gridDim.y) {
                max_val = fmaxf(max_val, x[i]);
                sum_val += x[i];
            }

            float min_val = INFINITY;
            float sum_sq = 0.0f;

            for (int64_t i = start_idx; i < end_idx; i += blockDim.y * gridDim.y) {
                min_val = fminf(min_val, x[i]);
                sum_sq += x[i] * x[i];
            }

            float mean = sum_val * inv_group_size;
            float var = (sum_sq - mean * sum_val) * inv_group_size;
            float inv_std = sqrtf(var + eps) * sqrt_inv_var;

            for (int64_t i = start_idx; i < end_idx; i += blockDim.y * gridDim.y) {
                float val = (x[i] - mean) * inv_std;
                val = val * weight_ptr[g] + bias_ptr[g];
                output[i] = val;
            }
        }
    }

    return output;
}

torch::Tensor cublas_gemm_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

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

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor cublas_gemm_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor hardtanh_mish_cuda(torch::Tensor input);
torch::Tensor groupnorm_cuda(torch::Tensor x, int64_t num_groups, int64_t group_size, float eps, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cublas_gemm_bias_cuda', 'hardtanh_mish_cuda', 'groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups