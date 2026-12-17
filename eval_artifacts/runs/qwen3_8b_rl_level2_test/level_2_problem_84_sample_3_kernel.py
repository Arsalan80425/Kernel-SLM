import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused BatchNorm, scaling, and softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_bn_scale_softmax_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* running_mean,
    float* running_var,
    float eps,
    float* output,
    int N,
    int C) {
    extern __shared__ float sdata[];
    int c = blockIdx.x;
    int n = threadIdx.x;

    if (n >= N) return;

    float x = input[n * C + c];
    float inv_std = rsqrtf(running_var[c] + eps);

    // BatchNorm
    float bn_x = (x - running_mean[c]) * inv_std * gamma[c] + beta[c];

    // Scale
    bn_x *= gamma[c];

    // Softmax
    sdata[threadIdx.x] = bn_x;
    __syncthreads();

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i]);
    }
    __syncthreads();
    max_val = warp_reduce_max(max_val);

    float sum_val = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sum_val += expf(sdata[i] - max_val);
    }
    __syncthreads();
    sum_val = warp_reduce_sum(sum_val);
    float softmax = expf(sdata[n] - max_val) / sum_val;

    output[n * C + c] = softmax;
}

torch::Tensor fused_bn_scale_softmax_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps) {
    int N = input.size(0);
    int C = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    dim3 grid(C);
    dim3 block(N);

    fused_bn_scale_softmax_kernel<<<grid, block, C * sizeof(float)>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        N,
        C
    );

    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);
    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f, beta = 0.f;
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &CUBLAS_OP_N, sizeof(CUBLAS_OP_N));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias.data_ptr<float>(), sizeof(float*));

    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transB, sizeof(transB));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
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
torch::Tensor fused_bn_scale_softmax_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_scale_softmax_cuda', 'linear_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.gemm.weight, self.gemm.bias)
        x = fused_ops.fused_bn_scale_softmax_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )
        return x