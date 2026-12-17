import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for linear, GELU, and fused softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// Linear layer with cuBLASLt
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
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
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, A, A_desc, B, B_desc, nullptr, bias_ptr, epilogue, C, C_desc, C, C_desc,
                   nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}

// Fused GELU + Softmax kernel
__global__ void gelu_softmax_kernel(const float *input, float *output, int M, int N) {
    extern __shared__ float shared[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= M) return;

    // Load input elements into shared memory
    int idx = tid;
    while (idx < N) {
        shared[idx] = input[row * N + idx];
        idx += blockDim.x;
    }
    __syncthreads();

    // Compute GELU
    for (int i = tid; i < N; i += blockDim.x) {
        float x = shared[i];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        shared[i] = x * cdf;
    }
    __syncthreads();

    // Find max value
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, shared[i]);
    }
    __syncthreads();

    // Compute sum of exp(x - max_val)
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += expf(shared[i] - max_val);
    }
    __shared__ float s_sum;
    s_sum = sum;
    __syncthreads();

    // Compute softmax
    for (int i = tid; i < N; i += blockDim.x) {
        output[row * N + i] = expf(shared[i] - max_val) / s_sum;
    }
}

torch::Tensor gelu_softmax_cuda(torch::Tensor input) {
    int M = input.size(0);
    int N = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    gelu_softmax_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), M, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor gelu_softmax_cuda(torch::Tensor input);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'gelu_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        x = fused_ops.gelu_softmax_cuda(x)
        return x