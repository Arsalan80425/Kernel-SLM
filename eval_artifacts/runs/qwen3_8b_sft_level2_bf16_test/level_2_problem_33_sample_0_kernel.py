import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for scaled GEMM and fused BatchNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void scale_kernel(const float* input, float* output, const float* scale, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale[idx];
    }
}

torch::Tensor scaled_gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}

torch::Tensor bn_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = x.size(0);
    int C = x.size(1);

    auto output = torch::empty_like(x);

    const float *gamma = weight.data_ptr<float>();
    const float *beta = bias.data_ptr<float>();
    const float *mean = running_mean.data_ptr<float>();
    const float *var = running_var.data_ptr<float>();

    const float inv_std = 1.0f / sqrtf(var[0] + eps);

    __global__ void bn_kernel(const float *x, const float *gamma, const float *beta, const float *mean, const float inv_std, float *output, int N, int C) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < N * C) {
            int n = idx / C;
            int c = idx % C;
            float val = (x[idx] - mean[c]) * inv_std * gamma[c] + beta[c];
            output[idx] = val;
        }
    }

    int num_blocks = (N * C + 255) / 256;
    bn_kernel<<<num_blocks, 256>>>(x.data_ptr<float>(), gamma, beta, mean, inv_std, output.data_ptr<float>(), N, C);

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor bn_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_gemm_cuda', 'bn_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = fused_ops.scaled_gemm_cuda(x, self.gemm.weight, self.gemm.bias)
        x = fused_ops.bn_cuda(x, self.scale, self.bn.bias, self.bn.running_mean, self.bn.running_var, self.bn.eps)
        return x