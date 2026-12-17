import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for optimized model operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_add_mul_kernel(const float* x, const float* y, float* out, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        out[idx] = (x[idx] + y[idx]) * y[idx];
    }
}

torch::Tensor fused_add_mul_cuda(torch::Tensor x, torch::Tensor y) {
    auto out = torch::empty_like(x);
    int num_elements = x.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    fused_add_mul_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), num_elements);
    return out;
}

torch::Tensor bmm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = x.data_ptr<float>();
    const float *B = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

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
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, M, N, M);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, A, B, nullptr, C, nullptr, C_desc, nullptr, output.data_ptr<float>(), C_desc, nullptr,
                   preference, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}

torch::Tensor instance_norm_cuda(torch::Tensor x, torch::Tensor running_mean, torch::Tensor running_var, float eps, float momentum) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto input = x.contiguous();
    auto output = torch::empty_like(input);

    const float *mean_ptr = running_mean.data_ptr<float>();
    const float *var_ptr = running_var.data_ptr<float>();

    const float *input_ptr = input.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = (N * C + block_size - 1) / block_size;

    instance_norm_kernel<<<grid_size, block_size>>>(
        input_ptr, mean_ptr, var_ptr, output_ptr, N, C, H, W, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor instance_norm_cuda(torch::Tensor x, torch::Tensor running_mean, torch::Tensor running_var, float eps, float momentum);
torch::Tensor fused_add_mul_cuda(torch::Tensor x, torch::Tensor y);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['bmm_cuda', 'instance_norm_cuda', 'fused_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = fused_ops.bmm_cuda(x, self.bmm.weight, self.bmm.bias)
        x = fused_ops.instance_norm_cuda(x, self.instance_norm.running_mean, self.instance_norm.running_var, self.instance_norm.eps, self.instance_norm.momentum)
        x = fused_ops.fused_add_mul_cuda(x, y)
        return x