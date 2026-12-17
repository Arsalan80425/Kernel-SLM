import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D convolution and fused Mish-Tanh activation
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <c10/cuda/CUDADevice.h>

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          std::vector<int64_t> stride, std::vector<int64_t> padding,
                          std::vector<int64_t> dilation, bool transpose) {
    int N = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int out_channels = weight.size(0);
    int D_out = (D_in + 2 * padding[0] - dilation[0] * (weight.size(3) - 1) - 1) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - dilation[1] * (weight.size(4) - 1) - 1) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - dilation[2] * (weight.size(5) - 1) - 1) / stride[2] + 1;

    torch::Tensor output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvDesc_t conv_desc;
    cublasLtConvDescCreate(&conv_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans = transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CROSS_CORRELATION;
    cublasLtConvTransposeMode_t transpose_mode = transpose ? CUBLASLT_CONVOLUTION_TRANSPOSED : CUBLASLT_CONVOLUTION_NORMAL;

    cublasLtConvDescSetConv(conv_desc, mode, transpose_mode, stride.data(), padding.data(), dilation.data(),
                            trans, CUBLAS_OP_T, CUBLAS_OP_N);

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetEpilogue(matmul_desc, epilogue);

    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, const_cast<void*>(bias_ptr), sizeof(bias_ptr));

    auto input_strides = input.stride();
    auto weight_strides = weight.stride();
    auto output_strides = output.stride();

    const float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvolutionForward(handle, conv_desc, matmul_desc, &alpha,
                               input.data_ptr<float>(), input_strides[0], input_strides[1], input_strides[2],
                               input_strides[3], input_strides[4],
                               weight.data_ptr<float>(), weight_strides[0], weight_strides[1], weight_strides[2],
                               weight_strides[3], weight_strides[4], weight_strides[5],
                               &beta, output.data_ptr<float>(), output_strides[0], output_strides[1],
                               output_strides[2], output_strides[3], output_strides[4],
                               output.data_ptr<float>(), output_strides[0], output_strides[1],
                               output_strides[2], output_strides[3], output_strides[4],
                               bias.data_ptr<float>(), workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtConvDescDestroy(conv_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}

__global__ void mish_tanh_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float softplus = log1pf(expf(x));
        float mish = x * tanhf(softplus);
        output[idx] = tanhf(mish);
    }
}

torch::Tensor mish_tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          std::vector<int64_t> stride, std::vector<int64_t> padding,
                          std::vector<int64_t> dilation, bool transpose);
torch::Tensor mish_tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda', 'mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        stride = list(self.conv.stride)
        padding = list(self.conv.padding)
        dilation = list(self.conv.dilation)
        return fused_ops.mish_tanh_cuda(fused_ops.conv3d_cuda(x, self.conv.weight, self.conv.bias, 
                                                              stride, padding, dilation, False))