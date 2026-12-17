import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv + BatchNorm + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void scale_kernel(const float* input, float* output, float scale, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale;
    }
}

torch::Tensor scale_cuda(torch::Tensor input, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scale, num_elements);
    return output;
}

torch::Tensor conv_bn_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = training ? CUBLASLT_EPILOGUE_BN_SP + CUBLASLT_EPILOGUE_SCALE_BIAS : CUBLASLT_EPILOGUE_BN_SP;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));

    cublasLtMatrixLayout_t x_layout, weight_layout, output_layout;
    cublasLtMatrixLayoutCreate(&x_layout, CUBLAS_COMPUTE_32F, C, H * W, H * W);
    cublasLtMatrixLayoutCreate(&weight_layout, CUBLAS_COMPUTE_32F, C, C, C);
    cublasLtMatrixLayoutCreate(&output_layout, CUBLAS_COMPUTE_32F, C, H * W, H * W);

    const float* bn_weight = training ? weight.data_ptr<float>() : running_mean.data_ptr<float>();
    const float* bn_bias = training ? bias.data_ptr<float>() : running_var.data_ptr<float>();

    float alpha = 1.f;
    float beta = 0.f;

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    torch::Tensor output = torch::empty({N, C, H, W}, x.options());

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   x.data_ptr<float>(), x_layout,
                   bn_weight, weight_layout,
                   &beta,
                   output.data_ptr<float>(), output_layout,
                   output.data_ptr<float>(), output_layout,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(x_layout);
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(output_layout);
    cublasLtDestroy(handle);

    return output;
}
"""

cpp_src = """
torch::Tensor scale_cuda(torch::Tensor input, float scale);
torch::Tensor conv_bn_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scale_cuda', 'conv_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = fused_ops.conv_bn_cuda(x, 
            self.conv.weight, 
            self.conv.bias, 
            self.bn.running_mean, 
            self.bn.running_var, 
            self.bn.eps, 
            self.training)
        return fused_ops.scale_cuda(x, self.scaling_factor)