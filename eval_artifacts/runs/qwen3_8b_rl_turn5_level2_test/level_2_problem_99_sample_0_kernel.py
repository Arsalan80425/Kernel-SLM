import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GELU and Softmax CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = x * cdf;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void softmax_kernel(const float* input, float* output, int num_rows, int num_cols) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= num_rows) return;

    int tid = threadIdx.x;
    float val = input[row * num_cols + tid];
    sdata[tid] = val;
    __syncthreads();

    // Find max
    float max_val = -INFINITY;
    for (int i = tid; i < num_cols; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i]);
    }
    __syncthreads();
    max_val = warp_reduce_max(max_val);
    __syncthreads();

    // Subtract max
    if (tid < num_cols) sdata[tid] -= max_val;
    __syncthreads();

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = tid; i < num_cols; i += blockDim.x) {
        sum += expf(sdata[i]);
    }
    __syncthreads();
    sum = warp_reduce_sum(sum);
    __syncthreads();

    // Normalize
    if (tid < num_cols) {
        output[row * num_cols + tid] = expf(sdata[tid]) / sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int num_rows = input.size(0);
    int num_cols = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = num_rows;
    size_t shared_mem = block_size * sizeof(float);
    softmax_kernel<<<grid_size, block_size, shared_mem>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_rows, num_cols);
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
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

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor softmax_cuda(torch::Tensor input);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda', 'softmax_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        x = fused_ops.gelu_cuda(x)
        x = fused_ops.softmax_cuda(x)
        return x