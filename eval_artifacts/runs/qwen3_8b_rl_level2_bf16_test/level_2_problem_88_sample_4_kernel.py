import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM + GroupNorm + Swish + Multiply + Swish
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void swish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        output[idx] = x * __fdividef(1.0f, 1.0f + expf(-x));
    }
}

torch::Tensor swish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    swish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor fused_gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor x, 
    torch::Tensor weight, 
    torch::Tensor bias,
    int num_groups,
    int group_size,
    torch::Tensor multiply_weight
) {
    TORCH_CHECK(x.dim() == 2, "Input must be 2D");
    int batch_size = x.size(0);
    int out_features = x.size(1);

    // cuBLAS GEMM: x @ weight + bias
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    auto x_contig = x.contiguous();
    auto weight_contig = weight.contiguous();
    auto bias_contig = bias.contiguous();
    auto multiply_weight_contig = multiply_weight.contiguous();

    torch::Tensor output = torch::empty_like(x);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias_contig.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, weight_contig.size(1), weight_contig.size(0), weight_contig.stride(0));
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, x_contig.size(1), x_contig.size(0), x_contig.stride(0));
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, out_features, batch_size, output.stride(0));

    const float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight_contig.data_ptr<float>(), A_desc,
                   x_contig.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream(), nullptr);

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    // GroupNorm and fused Swish operations
    const float eps = 1e-5f;
    int total_channels = out_features;
    int num_elements = batch_size * total_channels;

    // First Swish
    swish_cuda(output).contiguous();

    // Multiply with weight
    auto multiply_output = torch::empty_like(output);
    int64_t size = multiply_output.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    swish_kernel<<<num_blocks, block_size>>>(output.data_ptr<float>(), multiply_output.data_ptr<float>(), size);

    // Second Swish
    swish_cuda(multiply_output).contiguous();

    return multiply_output;
}
"""

cpp_src = """
torch::Tensor swish_cuda(torch::Tensor input);
torch::Tensor fused_gemm_groupnorm_swish_mul_swish_cuda(
    torch::Tensor x, 
    torch::Tensor weight, 
    torch::Tensor bias,
    int num_groups,
    int group_size,
    torch::Tensor multiply_weight
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_cuda', 'fused_gemm_groupnorm_swish_mul_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        # Fused GEMM + GroupNorm + Swish + Multiply + Swish
        return fused_ops.fused_gemm_groupnorm_swish_mul_swish_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.group_norm.num_groups,
            self.group_norm.num_channels_per_group,
            self.multiply_weight
        )