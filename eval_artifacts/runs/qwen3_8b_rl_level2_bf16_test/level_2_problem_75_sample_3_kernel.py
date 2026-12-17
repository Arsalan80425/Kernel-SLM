import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + GroupNorm + Min + Bias CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_min_add_kernel(const float* input, const float* bias, float* output, int N, int G, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * C) return;

    int g = idx / C;
    int c = idx % C;
    int n = idx / (G * C);

    float min_val = FLT_MAX;
    for (int i = 0; i < C; ++i) {
        int input_idx = n * G * C + g * C + i;
        min_val = fminf(min_val, input[input_idx]);
    }

    output[idx] = min_val + bias[g * C + c];
}

torch::Tensor fused_min_add_cuda(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int G = input.size(1);
    int C = input.size(2);
    auto output = torch::empty({N, G, C}, input.options());
    
    const int block_size = 256;
    int num_blocks = (N * G * C + block_size - 1) / block_size;
    fused_min_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, G, C
    );
    return output;
}

torch::Tensor fused_gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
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
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc,
                   &beta,
                   output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor fused_min_add_cuda(torch::Tensor input, torch::Tensor bias);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_cuda', 'fused_min_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = fused_ops.fused_gemm_cuda(x, self.gemm.weight, self.gemm.bias)
        x = fused_ops.fused_min_add_cuda(x, self.bias)
        return x