import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, bias, Hardtanh, Mish, and GroupNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W, int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H * W) return;

    int group = idx / (H * W);
    int remainder = idx % (H * W);
    int h = remainder / W;
    int w = remainder % W;
    int n = idx / (G * H * W);
    int c_in_group = (C + G - 1) / G;

    float sum = 0.0f;
    for (int i = 0; i < c_in_group; ++i) {
        int c = group * c_in_group + i;
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        sum += val * val;
    }
    float mean = sum / c_in_group;
    float variance = (sum / c_in_group) - (mean * mean);
    variance = fmaxf(variance, 1e-5f);

    sum = 0.0f;
    for (int i = 0; i < c_in_group; ++i) {
        int c = group * c_in_group + i;
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        sum += val;
    }
    float mean2 = sum / c_in_group;
    float variance2 = (sum / c_in_group) - (mean2 * mean2);
    variance2 = fmaxf(variance2, 1e-5f);

    float normalized = (input[idx] - mean2) / sqrtf(variance2 + eps);
    normalized = fmaxf(fminf(normalized, 1.0f), -1.0f);
    normalized = normalized * (expf(normalized) / (1.0f + expf(normalized)));
    output[idx] = normalized;
}

torch::Tensor groupnorm_mish_cuda(torch::Tensor input, torch::Tensor bias, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;
    int total_elements = N * G * H * W;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}

torch::Tensor gemm_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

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

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc,
                   &beta,
                   output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor groupnorm_mish_cuda(torch::Tensor input, torch::Tensor bias, int num_groups, float eps);
torch::Tensor gemm_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['groupnorm_mish_cuda', 'gemm_bias_cuda'],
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
        x = fused_ops.gemm_bias_cuda(x, self.gemm.weight, self.gemm.bias)
        x = x + self.bias
        x = fused_ops.groupnorm_mish_cuda(x, self.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        return x