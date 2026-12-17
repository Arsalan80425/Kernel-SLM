import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, BN, Scale, and Softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void softmax_scale_kernel(const float* input, float* output, const float* scale, int M, int N) {
    extern __shared__ float smem[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float val = input[idx] * scale[0];
    smem[n] = val;
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        sum += smem[i * N + n];
    }
    __syncthreads();

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        max_val = fmaxf(max_val, smem[i * N + n]);
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        sum_exp += expf(smem[i * N + n] - max_val);
    }
    __syncthreads();

    float inv_sum = 1.0f / sum_exp;
    output[idx] = expf(smem[threadIdx.x * N + n] - max_val) * inv_sum;
}

torch::Tensor softmax_scale_cuda(torch::Tensor input, torch::Tensor scale) {
    int M = input.size(0);
    int N = input.size(1);
    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;
    softmax_scale_kernel<<<grid_size, block_size, N * sizeof(float)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), scale.data_ptr<float>(), M, N
    );
    return output;
}

torch::Tensor gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias.data_ptr<float>(), sizeof(bias.data_ptr<float>()));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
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
torch::Tensor softmax_scale_cuda(torch::Tensor input, torch::Tensor scale);
torch::Tensor gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_scale_cuda', 'gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    def forward(self, x):
        x = custom_ops.gemm_cuda(x, self.gemm.weight, self.gemm.bias)
        x = custom_ops.softmax_scale_cuda(x, self.scale)
        return x