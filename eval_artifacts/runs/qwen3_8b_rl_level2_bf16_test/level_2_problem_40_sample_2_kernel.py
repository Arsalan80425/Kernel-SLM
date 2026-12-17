import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul, scaling, and residual addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_softmax_kernel(const float* input, float* output, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    extern __shared__ float shm[];
    float* partial_sums = shm;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += input[row * D + i];
    }
    partial_sums[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        max_val = fmaxf(max_val, partial_sums[i]);
    }
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            max_val = fmaxf(max_val, max_val[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    float sum_val = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum_val += expf(input[row * D + i] - max_val);
    }
    partial_sums[threadIdx.x] = sum_val;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float total_sum = partial_sums[0];
    float inv_total_sum = 1.0f / total_sum;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        output[row * D + i] = expf(input[row * D + i] - max_val) * inv_total_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int N = input.size(0);
    int D = input.size(1);
    auto output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = N;
    size_t shared_mem_size = block_size * sizeof(float);
    fused_softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        D
    );
    return output;
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scale) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias.data_ptr<float>(), sizeof(bias.data_ptr<float>()));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc, &beta,
                   output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    auto scaled_output = output * scale;
    auto original_output = output;
    auto result = scaled_output + original_output;

    return result;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda', 'fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(x, self.matmul.weight, self.matmul.bias, self.scaling_factor)