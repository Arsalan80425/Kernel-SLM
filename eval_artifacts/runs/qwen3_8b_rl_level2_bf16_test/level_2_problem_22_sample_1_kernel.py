import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void scale_residual_clamp_kernel(const float* input, float* output, float scale_factor, float clamp_min, float clamp_max, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fminf(fmaxf(input[idx] * scale_factor * 2.0f, clamp_min), clamp_max);
    }
}

torch::Tensor scale_residual_clamp_cuda(torch::Tensor input, float scale_factor, float clamp_min, float clamp_max) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    scale_residual_clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scale_factor, clamp_min, clamp_max, num_elements);
    return output;
}

__global__ void logsumexp_mish_kernel(const float* input, float* output, int batch_size, int hidden_size) {
    extern __shared__ float smem[];
    float* shared_max = smem;
    float* shared_sum = smem + hidden_size;

    int row = blockIdx.x;
    if (row >= batch_size) return;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        max_val = fmaxf(max_val, input[row * hidden_size + i]);
    }
    shared_max[threadIdx.x] = max_val;
    __syncthreads();

    float max_sum = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        max_sum += expf(input[row * hidden_size + i] - shared_max[0]);
    }
    shared_sum[threadIdx.x] = max_sum;
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        sum += shared_sum[i];
    }
    sum = __shfl_reduce_sum_sync(0xFFFFFFFF, sum);
    if (threadIdx.x == 0) {
        shared_sum[0] = sum;
    }
    __syncthreads();

    float log_sum = logf(shared_sum[0]) + shared_max[0];
    output[row] = log_sum * tanhf(log_sum);

    float softplus = log1pf(expf(log_sum));
    float tanh_val = tanhf(softplus);
    output[row] = log_sum * tanh_val;
}

torch::Tensor logsumexp_mish_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "logsumexp_mish_cuda only supports dim=1");
    auto output = torch::empty({input.size(0), 1}, input.options());
    int batch_size = input.size(0);
    int hidden_size = input.size(1);
    const int block_size = 256;
    size_t smem_size = (block_size * 2) * sizeof(float);
    logsumexp_mish_kernel<<<batch_size, block_size, smem_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), batch_size, hidden_size
    );
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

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
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor scale_residual_clamp_cuda(torch::Tensor input, float scale_factor, float clamp_min, float clamp_max);
torch::Tensor logsumexp_mish_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'scale_residual_clamp_cuda', 'logsumexp_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.matmul.weight, self.matmul.bias)
        x = custom_ops.scale_residual_clamp_cuda(x, self.scale_factor, self.clamp_min, self.clamp_max)
        x = custom_ops.logsumexp_mish_cuda(x, 1)
        return x