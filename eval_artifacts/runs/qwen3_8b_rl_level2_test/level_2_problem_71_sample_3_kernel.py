import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv2d, division, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor conv_div_leaky_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float divisor, int kernel_size, int stride, int padding) {
    auto input = x.contiguous();
    auto output = torch::empty_like(x);

    int channels = input.size(1);
    int spatial_size = input.size(2) * input.size(3);
    int M = input.numel() / channels;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    // Create Conv2d descriptor
    cublasLtConvDesc_t conv_desc;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CONVOLUTION;
    cublasLtConvTransposeMode_t transpose = CUBLASLT_CONVOLUTION_TRANPOSE_MODE_NORMAL;
    cublasLtDataType_t data_type = CUBLASLT_DATA_FLOAT32;
    cublasLtConvDescCreate(&conv_desc, mode, transpose, data_type, channels, channels, 1, 1, 1,
                           kernel_size, kernel_size, 1, 1, 1, 1, stride, stride, 1, 1,
                           padding, padding, 0, 0, 1, 1);

    // Create bias descriptor
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, data_type);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));

    // Allocate temporary storage
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    // Execute convolution
    const float alpha = 1.f;
    const float beta = 0.f;
    cublasLtConvolutionBiasActivationStridedEpilogue(handle, conv_desc, matmul_desc,
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        weight.stride(0), weight.stride(1), weight.stride(2), weight.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        alpha, beta, workspace.get(), workspace_size, nullptr, 0);

    return output;
}
"""

cpp_src = """
torch::Tensor conv_div_leaky_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float divisor, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_div_leaky_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return conv_ext.conv_div_leaky_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.divisor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )