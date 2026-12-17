import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Convolution using cuDNN
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           std::string padding, int stride_h, int stride_w) {
    int input_n = input.size(0);
    int input_c = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int output_h = (input_h + 2 * padding - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding - kernel_w) / stride_w + 1;

    auto output = torch::empty({input_n, weight.size(0), output_h, output_w}, input.options());

    const float *input_ptr = input.contiguous().data_ptr<float>();
    const float *weight_ptr = weight.contiguous().data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const float alpha = 1.0f, beta = 0.0f;
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvDesc_t conv_desc;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CONVOLUTION;
    cublasLtConvTransposeMode_t transpose = CUBLASLT_CONVOLUTION_TRANSPOSE_MODE_NORMAL;
    cublasLtConvDescCreate(&conv_desc, mode, transpose, CUBLAS_COMPUTE_32F, handle.get());

    cublasOperation_t trans_weight = CUBLAS_OP_T;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, handle.get());
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_weight, sizeof(trans_weight));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_weight, sizeof(trans_weight));

    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PAD_HEIGHT, &padding, sizeof(padding));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PAD_WIDTH, &padding, sizeof(padding));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_HEIGHT, &stride_h, sizeof(stride_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_WIDTH, &stride_w, sizeof(stride_w));

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvForward(handle,
                        conv_desc,
                        &alpha,
                        input_ptr,
                        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
                        weight_ptr,
                        weight.stride(0), weight.stride(1), weight.stride(2), weight.stride(3),
                        bias_ptr,
                        nullptr,
                        &beta,
                        output_ptr,
                        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
                        output_ptr,
                        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
                        workspace.get(),
                        workspace_size,
                        at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtConvDescDestroy(conv_desc);
    return output;
}

// Min reduction kernel
__global__ void min_reduction_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        min_val = fminf(min_val, input[input_idx]);
    }

    int output_idx = n * H * W + h * W + w;
    output[output_idx] = min_val;
}

torch::Tensor min_reduction_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({N, 1, H, W}, input.options());

    const int block_size = 256;
    int num_blocks = (N * H * W + block_size - 1) / block_size;
    min_reduction_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W);
    return output;
}

// Tanh kernel
__global__ void tanh_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = tanhf(input[idx]);
    }
}

torch::Tensor tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

// Load CUDA extension
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           std::string padding, int stride_h, int stride_w);
torch::Tensor min_reduction_cuda(torch::Tensor input);
torch::Tensor tanh_cuda(torch::Tensor input);

// CUDA extension for optimized model
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           std::string padding, int stride_h, int stride_w) {
    return conv2d_cuda(input, weight, bias, padding, stride_h, stride_w);
}

torch::Tensor min_reduction_cuda(torch::Tensor input) {
    return min_reduction_cuda(input);
}

torch::Tensor tanh_cuda(torch::Tensor input) {
    return tanh_cuda(input);
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           std::string padding, int stride_h, int stride_w);
torch::Tensor min_reduction_cuda(torch::Tensor input);
torch::Tensor tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda', 'min_reduction_cuda', 'tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        padding = 'same'  # Assuming 'same' padding for convolution
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        x = custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, padding, stride_h, stride_w)
        x = custom_ops.min_reduction_cuda(x)
        x = custom_ops.tanh_cuda(x)
        x = custom_ops.tanh_cuda(x)
        return x