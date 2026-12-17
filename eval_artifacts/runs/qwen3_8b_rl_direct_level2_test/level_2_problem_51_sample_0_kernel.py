import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* subtract,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    float alpha,
    float beta,
    float epsilon
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load input and subtract
    float* input_ptr = input + row * K;
    float* subtract_ptr = subtract;
    float* weight_ptr = weight;
    float* bias_ptr = bias;

    // Compute GEMM
    float* C = sdata;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const float *A = weight_ptr;
    const float *B = input_ptr;
    float *C_out = C;
    const float *bias = bias_ptr;

    const float alpha_val = alpha;
    const float beta_val = beta;

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha_val, A, A_desc, B, B_desc, &beta_val, C_out, C_desc, C_out, C_desc, nullptr, workspace, workspace_size, at::cuda::getCurrentCUDAStream());

    // Compute GlobalAvgPool
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += C_out[i * M + row];
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        C_out[row * N + threadIdx.x] = sum / N;
    }

    // Compute LogSumExp
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, C_out[i * M + row]);
    }
    max_val = warp_reduce_max(max_val);
    if (threadIdx.x == 0) {
        C_out[row * N + threadIdx.x] = logf(warp_reduce_sum(expf(C_out[i * M + row] - max_val)) / N) + max_val;
    }

    // Compute GELU
    float x = C_out[row * N + threadIdx.x];
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    C_out[row * N + threadIdx.x] = gelu;

    // Compute ResidualAdd
    C_out[row * N + threadIdx.x] += input_ptr[row * K + threadIdx.x];

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor subtract,
    torch::Tensor weight,
    torch::Tensor bias,
    float alpha,
    float beta,
    float epsilon
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = N * sizeof(float);

    fused_ops_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        subtract.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        alpha,
        beta,
        epsilon
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract, torch::Tensor weight, torch::Tensor bias, float alpha, float beta, float epsilon);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.subtract,
            self.gemm.weight,
            self.gemm.bias,
            1.0,
            0.0,
            1e-5
        )