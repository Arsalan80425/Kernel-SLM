import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void mish_sub_kernel(const float* input, float* output, int num_elements, float sub1, float sub2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx] - sub1 - sub2;
        float softplus = logf(1.0f + expf(x));
        output[idx] = x * tanhf(softplus);
    }
}

torch::Tensor mish_sub_cuda(torch::Tensor input, float sub1, float sub2) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_sub_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements, sub1, sub2);
    return output;
}

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const float *A = weight.data_ptr<float>();
    const float *B = input.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, C_in, kernel_size, C_in);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, C_in, H_in, W_in);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, C_out, H_out, W_out, C_out);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtDestroy(handle);

    return output;
}
"""

cpp_src = """
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
torch::Tensor mish_sub_cuda(torch::Tensor input, float sub1, float sub2);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_cuda', 'mish_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        x = fused_ops.conv_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        x = fused_ops.mish_sub_cuda(x, self.subtract_value_1, self.subtract_value_2)
        return x