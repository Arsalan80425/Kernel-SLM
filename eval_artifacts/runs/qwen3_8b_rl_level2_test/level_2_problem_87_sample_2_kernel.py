import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void mish_sub_kernel(const float* input, float* output, float sub1, float sub2, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] - sub1 - sub2;
        float softplus = log1pf(expf(val));
        output[idx] = val * tanhf(softplus);
    }
}

torch::Tensor mish_sub_cuda(torch::Tensor input, float sub1, float sub2) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_sub_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), sub1, sub2, num_elements);
    return output;
}

torch::Tensor conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, bool use_bias) {
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto output = torch::empty({x.size(0), weight.size(0), x.size(2) + 2*padding_h - dilation_h*(dilation_h - 1), x.size(3) + 2*padding_w - dilation_w*(dilation_w - 1)}, x.options());
    
    cublasLtConvolutionDesc_t conv_desc;
    cublasLtConvolutionDescCreate(&conv_desc, CUBLASLT_CONVOLUTION_TYPE_CONVOLUTION);
    
    cublasOperation_t trans_weight = CUBLAS_OP_T;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CROSS_CORRELATION;
    cublasLtConvTransposeMode_t trans = CUBLASLT_CONVOLUTION_TRANSPOSE_MODE_NORMAL;
    
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_CONVOLUTION_MODE, &mode, sizeof(mode));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_H, &stride_h, sizeof(stride_h));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_W, &stride_w, sizeof(stride_w));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PADDING_H, &padding_h, sizeof(padding_h));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PADDING_W, &padding_w, sizeof(padding_w));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_DILATION_H, &dilation_h, sizeof(dilation_h));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_DILATION_W, &dilation_w, sizeof(dilation_w));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDES, &stride_h, sizeof(stride_h));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_TRANSPOSE, &trans, sizeof(trans));
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_OPERATION, &trans_weight, sizeof(trans_weight));
    
    auto epilogue = use_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_NONE;
    cublasLtConvolutionDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    
    cublasLtMatrixLayout_t weight_layout, input_layout, output_layout;
    cublasLtMatrixLayoutCreate(&weight_layout, CUBLAS_LAYOUT_COL_MAJOR, weight.size(0), weight.size(1), weight.stride(0));
    cublasLtMatrixLayoutCreate(&input_layout, CUBLAS_LAYOUT_COL_MAJOR, x.size(1), x.size(2), x.size(2));
    cublasLtMatrixLayoutCreate(&output_layout, CUBLAS_LAYOUT_COL_MAJOR, weight.size(0), x.size(2) + 2*padding_h - dilation_h*(dilation_h - 1), x.size(3) + 2*padding_w - dilation_w*(dilation_w - 1));
    
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_weight, sizeof(trans_weight));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_weight, sizeof(trans_weight));
    
    float alpha = 1.f, beta = 0.f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);
    
    cublasLtConvolution(handle, conv_desc, matmul_desc, &alpha, 
                       weight.data_ptr<float>(), weight_layout,
                       x.data_ptr<float>(), input_layout,
                       &beta, output.data_ptr<float>(), output_layout,
                       output.data_ptr<float>(), output_layout,
                       workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());
    
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(output_layout);
    cublasLtConvolutionDescDestroy(conv_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    return output;
}
"""

cpp_src = """
torch::Tensor mish_sub_cuda(torch::Tensor input, float sub1, float sub2);
torch::Tensor conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, bool use_bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_sub_cuda', 'conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        dilation_h = self.conv.dilation[0]
        dilation_w = self.conv.dilation[1]
        use_bias = self.conv.bias is not None
        x = fused_ops.conv_cuda(x, self.conv.weight, self.conv.bias, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, use_bias)
        x = fused_ops.mish_sub_cuda(x, self.subtract_value_1, self.subtract_value_2)
        return x