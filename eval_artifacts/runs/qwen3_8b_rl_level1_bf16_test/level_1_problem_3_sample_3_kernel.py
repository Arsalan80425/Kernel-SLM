import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for batched GEMM using cuBLAS
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 3, "A must be 3D");
    TORCH_CHECK(B.dim() == 3, "B must be 3D");
    TORCH_CHECK(A.size(0) == B.size(0), "Batch size mismatch");
    TORCH_CHECK(A.size(2) == B.size(1), "Matrix dimensions mismatch");

    auto output = torch::empty({A.size(0), A.size(1), B.size(2)}, A.options());

    const int batch_size = A.size(0);
    const int M = A.size(1);
    const int K = A.size(2);
    const int N = B.size(2);

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    const cublasLtMatmulDescr_t matmul_desc = cublasLtMatmulDescrCreate();
    cublasLtMatmulDescrSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_OPERATION_TRANSPOSE, sizeof(cublasLtOperation_t));
    cublasLtMatmulDescrSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSPOSEB, CUBLASLT_OPERATION_TRANSPOSE, sizeof(cublasLtOperation_t));

    const cublasOperation_t transA = CUBLAS_OP_T;
    const cublasOperation_t transB = CUBLAS_OP_T;

    const auto epilogue = CUBLASLT_EPILOGUE_BIAS;

    const auto bias_ptr = c10::optional<at::Tensor>();
    const auto bias_desc = cublasLtEpilogueDescCreate();
    cublasLtEpilogueDescSetAttribute(bias_desc, CUBLASLT_EPILOGUE_BIAS_POINTER, bias_ptr.get_ptr(), sizeof(const float*));

    cublasLtMatmulDescrSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue, sizeof(cublasLtEpilogue_t));
    cublasLtMatmulDescrSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE_BIAS_POINTER, bias_ptr.get_ptr(), sizeof(const float*));

    const cublasLtMatrixLayout_t A_desc = cublasLtMatrixLayoutCreate(CUBLAS_COMPUTE_32F, K, M, K);
    const cublasLtMatrixLayout_t B_desc = cublasLtMatrixLayoutCreate(CUBLAS_COMPUTE_32F, K, N, K);
    const cublasLtMatrixLayout_t C_desc = cublasLtMatrixLayoutCreate(CUBLAS_COMPUTE_32F, M, N, M);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference = cublasLtMatmulPreferenceCreate();
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, B.data_ptr<float>(), B_desc, A.data_ptr<float>(), A_desc, &beta,
                   output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtEpilogueDescDestroy(bias_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescrDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
bmm_extension = load_inline(
    name='bmm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return bmm_extension.bmm_cuda(A, B)