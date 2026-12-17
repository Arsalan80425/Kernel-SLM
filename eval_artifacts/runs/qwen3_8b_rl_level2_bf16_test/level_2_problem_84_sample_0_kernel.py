```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for GEMM, BatchNorm, and Softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void softmax_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    int col = blockIdx.y;

    // Calculate the index in the row
    int idx = row * num_elements + col;
    float val = input[idx];
    shared[tid] = val;
    __syncthreads();

    // Compute max
    float max_val = -INFINITY;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        max_val = fmaxf(max_val, shared[i]);
    }
    __syncthreads();

    // Compute sum
    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        sum += expf(shared[i] - max_val);
    }
    __syncthreads();

    // Compute sum with warp reduction
    sum = warp_reduce_sum(sum);
    __syncthreads();

    // Compute final value
    float result = expf(shared[tid] - max_val) / sum;
    output[idx] = result;
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int num_elements = input.size(1);
    torch::Tensor output = torch::empty_like(input);

    dim3 grid(batch_size, 1);
    dim3 block(256);
    size_t shared_size = 256 * sizeof(float);

    softmax_kernel<<<grid, block, shared_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    return output;
}

torch::Tensor batchnorm_cuda(torch::Tensor x, c10::optional<torch::Tensor> gamma, c10::optional<torch::Tensor> beta,
                             c10::optional<torch::Tensor> running_mean, c10::optional<torch::Tensor> running_var,
                             float eps, bool training, float momentum) {
    TORCH_CHECK(x.dim() == 2, "Input must be 2D");
    int64_t B = x.size(0);
    int64_t C = x.size(1);

    // Get parameters
    auto gamma_val = gamma.value_or(torch::ones({C}, x.options()));
    auto beta_val = beta.value_or(torch::zeros({C}, x.options()));
    auto mean_val = running_mean.value_or(torch::zeros({C}, x.options()));
    auto var_val = running_var.value_or(torch::ones({C}, x.options()));

    torch::Tensor output = torch::empty_like(x);

    const float* gamma_ptr = gamma_val.data_ptr<float>();
    const float* beta_ptr = beta_val.data_ptr<float>();
    const float* mean_ptr = mean_val.data_ptr<float>();
    const float* var_ptr = var_val.data_ptr<float>();

    const float* input_ptr = x.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    const float inv_std = 1.0f / sqrtf(var_val + eps);

    // Launch kernel
    const int block_size = 256;
    const int grid_size = (B + block_size - 1) / block_size;

    batchnorm_kernel<<<grid_size, block_size>>>(
        input_ptr, output_ptr, gamma_ptr, beta_ptr, mean_ptr, var_ptr, inv_std,
        C, B, eps, training, momentum
    );

    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(1) == x.size(1), "Weight and input dimensions mismatch");
    TORCH_CHECK(weight.size(0) == bias.size(0), "Weight and bias dimensions mismatch");

    auto output = torch::empty({x.size(0), weight.size(0)}, x.options());

    const float* x_ptr = x.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr_attr = bias_ptr;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr_attr, sizeof(bias_ptr_attr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
                                        sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight_ptr, A_desc, x_ptr, B_desc, &beta, output_ptr, C_desc,
                   output_ptr, C_desc, nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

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
torch::Tensor batchnorm_cuda(torch::Tensor x, c10::optional<torch::Tensor> gamma, c10::optional<torch::Tensor> beta,
                             c10::optional<torch::Tensor> running_mean, c10::optional<torch::Tensor> running_var,
                             float eps, bool training, float momentum);
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'batchnorm_cuda', 'softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.gemm.weight, self.gemm.bias