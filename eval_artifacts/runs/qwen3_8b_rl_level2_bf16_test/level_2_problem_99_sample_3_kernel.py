import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear, GELU, and softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <torch/extension.h>

#define WARP_SIZE 32

// Fused linear, GELU, and softmax kernel
__global__ void fused_linear_gelu_softmax_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M, int K, int N) {
    
    extern __shared__ float sdata[];
    int batch = blockIdx.x;
    int row = threadIdx.x;

    // Load input and weight
    float val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int idx = batch * K + i;
        val += input[idx] * weight[i * N + row];
    }
    val += bias[row];

    // GELU
    float gelu = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    // Write to shared memory
    sdata[threadIdx.x] = gelu;
    __syncthreads();

    // Warp reduction for max
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        gelu = max(gelu, sdata[threadIdx.x + offset]);
        __syncthreads();
    }

    // First warp stores max
    if (threadIdx.x == 0) {
        sdata[0] = gelu;
        __syncthreads();
    }

    // Warp reduction for sum
    float sum = 0.0f;
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        sum += sdata[threadIdx.x + offset];
        __syncthreads();
    }
    sum += sdata[threadIdx.x];

    // First warp writes sum
    if (threadIdx.x == 0) {
        sdata[0] = sum;
        __syncthreads();
    }

    // Compute softmax
    if (batch < M) {
        output[batch * N + row] = exp(gelu - sdata[0]);
    }
}

torch::Tensor fused_linear_gelu_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    int block_size = 256;
    int grid_size = M;
    size_t shared_mem = N * sizeof(float);

    fused_linear_gelu_softmax_kernel<<<grid_size, block_size, shared_mem>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}

// cuBLASLt-based linear
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());
    const float* A = weight.data_ptr<float>();
    const float* B = x.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* C = output.data_ptr<float>();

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
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc,
                   nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_gelu_softmax_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_gelu_softmax_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_linear_gelu_softmax_cuda(
            x, self.linear.weight, self.linear.bias
        )