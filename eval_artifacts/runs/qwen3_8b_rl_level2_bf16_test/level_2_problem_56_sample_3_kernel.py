import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused linear, sigmoid, and sum reduction
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_linear_sigmoid_sum_kernel(const float* input, const float* weight, const float* bias, float* output, int batch_size, int input_size, int hidden_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;
    int tid = threadIdx.x;

    // Compute linear layer and sigmoid in parallel
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        int input_idx = batch_idx * input_size + i;
        int weight_idx = i * input_size;
        float val = input[input_idx] * weight[weight_idx];
        val += bias[i];
        val = 1.0f / (1.0f + expf(-val));
        sum += val;
    }

    // Block-wide sum reduction
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
    }

    if (tid == 0) {
        output[batch_idx] = sum;
    }
}

torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(0), "Input and weight dimensions mismatch");

    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(1);

    auto output = torch::empty({batch_size, 1}, input.options());

    dim3 grid(batch_size);
    dim3 block(256);

    fused_linear_sigmoid_sum_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto output = torch::empty({x.size(0), weight.size(0)}, x.options());
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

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
torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sigmoid_sum_cuda', 'linear_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return fused_ops.fused_linear_sigmoid_sum_cuda(x, self.linear.weight, self.linear.bias)