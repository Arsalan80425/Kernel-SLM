import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, max pooling, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, 
                            int batch_size, int in_features, 
                            int out_features, int kernel_size,
                            float scale_factor) {
    const int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* matmul_input = input + batch_idx * in_features;
    float* matmul_output = output + batch_idx * out_features;

    // Perform GEMM (matmul + bias) using cuBLAS
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    
    // Configure matrix layout: (in_features, 1) * (1, out_features)
    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));
    
    // Execute GEMM
    const size_t workspace_size = 1024 * 1024;
    float* workspace = static_cast<float*>(malloc(workspace_size));
    cublasLtMatmul(handle, matmul_desc, &alpha, 
                   matmul_input, in_features, 
                   self.bias.data_ptr<float>(), out_features,
                   &beta, matmul_output, out_features,
                   matmul_output, out_features,
                   nullptr, workspace, workspace_size, 
                   at::cuda::getCurrentCUDAStream());
    cublasLtMatmulDescDestroy(matmul_desc);

    // Perform max pooling with kernel size and stride
    const int pooled_size = out_features / kernel_size;
    const int stride = kernel_size;
    float* pool_output = matmul_output;

    // Perform sum reduction over pooled_size elements
    for (int i = threadIdx.x; i < pooled_size; i += blockDim.x) {
        pool_output[i] = fmaxf(pool_output[i * stride], pool_output[i * stride + 1]);
    }
    __syncthreads();

    // Apply scaling factor
    for (int i = threadIdx.x; i < pooled_size; i += blockDim.x) {
        pool_output[i] *= scale_factor;
    }
}

torch::Tensor fused_forward_cuda(torch::Tensor input, 
                                 torch::Tensor weight, 
                                 torch::Tensor bias,
                                 int kernel_size,
                                 float scale_factor) {
    const int batch_size = input.size(0);
    const int in_features = input.size(1);
    const int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features / kernel_size}, 
                              input.options().dtype(torch::kFloat32));
    
    const int block_size = 256;
    fused_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_features, out_features, kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_forward_cuda(torch::Tensor input, 
                                 torch::Tensor weight, 
                                 torch::Tensor bias,
                                 int kernel_size,
                                 float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_forward_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_forward_cuda(
            x, 
            self.matmul.weight, 
            self.matmul.bias, 
            self.max_pool.kernel_size[0], 
            self.scale_factor
        )