import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA code for fused operations and ConvTranspose2d
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float scaling, float* output, int num_elements, int bias_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int c = idx % bias_size;
        float val = input[idx] + bias[c];
        val = fmaxf(0.0f, fminf(1.0f, val));
        val *= scaling;
        val = fmaxf(0.0f, fminf(1.0f, val));
        val /= scaling;
        output[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_size = bias.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), scaling, output.data_ptr<float>(), num_elements, bias_size);
    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w) {
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int output_h = (input_h * stride_h + 2 * padding_h - output_padding_h) / stride_h + 1;
    int output_w = (input_w * stride_w + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), weight.size(0), output_h, output_w}, input.options());
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t input_layout, weight_layout, output_layout;
    cublasLtMatrixLayoutCreate(&input_layout, CUDA_R_32F, input.size(2), input.size(3), input.size(2));
    cublasLtMatrixLayoutCreate(&weight_layout, CUDA_R_32F, weight.size(0), weight.size(1), weight.size(0));
    cublasLtMatrixLayoutCreate(&output_layout, CUDA_R_32F, output.size(2), output.size(3), output.size(2));

    const float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, input.data_ptr<float>(), input_layout, weight.data_ptr<float>(), weight_layout, &beta, output.data_ptr<float>(), output_layout, output.data_ptr<float>(), output_layout, nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(output_layout);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the corrected CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        stride_h, stride_w = self.conv_transpose.stride
        padding_h, padding_w = self.conv_transpose.padding
        output_padding_h, output_padding_w = self.conv_transpose.output_padding
        x = custom_ops.conv_transpose_cuda(x, weight, bias, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w)
        x = custom_ops.fused_ops_cuda(x, self.bias, self.scaling_factor)
        return x