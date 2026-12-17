import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + instance norm + add + multiply
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_kernel(const float* input, const float* bias, const float* gamma, const float* beta, float* output, int N, int C, float eps) {
    int c = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float sdata[];
    float* sum_ptr = sdata;
    float* sum_sq_ptr = sdata + blockDim.x;

    // Compute sum and sum_sq
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        int idx = i * C + c;
        sum += input[idx];
        sum_sq += input[idx] * input[idx];
    }

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[256], s_sum_sq[256];
    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sum = s_sum[0];
        sum_sq = s_sum_sq[0];
        float mean = sum / N;
        float var = (sum_sq / N) - (mean * mean);
        sdata[0] = mean;
        sdata[1] = var + eps;
    }
    __syncthreads();

    float mean = sdata[0], var = sdata[1];
    float inv_std = rsqrtf(var);

    // Normalize and apply affine
    for (int i = tid; i < N; i += blockDim.x) {
        int idx = i * C + c;
        float x = (input[idx] - mean) * inv_std;
        output[idx] = x * gamma[c] + beta[c];
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    int N = input.size(0);
    int C = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    dim3 grid(C);
    dim3 block(block_size);
    fused_kernel<<<grid, block, 2 * sizeof(float)>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, eps
    );
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.dim() == 1, "x must be 1D");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(x.size(0) == weight.size(0), "Incompatible dimensions");

    int M = x.size(0);
    int K = weight.size(0);
    int N = weight.size(1);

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
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias.data_ptr<float>(), sizeof(float*));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream(), preference);

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = fused_ops.linear_cuda(x, self.bmm.weight, self.bmm.bias)
        x = fused_ops.instance_norm_cuda(x, self.instance_norm.weight, self.instance_norm.bias, self.instance_norm.eps)
        x = x + y
        x = x * y
        return x