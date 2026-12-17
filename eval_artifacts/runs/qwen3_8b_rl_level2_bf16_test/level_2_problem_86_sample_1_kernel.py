import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear (GEMM), division, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_div_gelu_kernel(const float* input, float divisor, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] / divisor;
        output[idx] = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    }
}

torch::Tensor fused_div_gelu_cuda(torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    fused_div_gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), divisor, output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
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
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc,
                   &beta, output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_div_gelu_cuda(torch::Tensor input, float divisor);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_div_gelu_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        x = fused_ops.fused_div_gelu_cuda(x, self.divisor)
        return x