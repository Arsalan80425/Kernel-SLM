import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused activation and batchnorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// Fused activation and batchnorm CUDA kernel
__global__ void fused_activation_bn_kernel(const float* input, const float* gamma, const float* beta, const float* running_mean, const float* running_var, float eps, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float val = input[idx];
    float sp = logf(1.0f + expf(val));
    float tanh_sp = tanhf(sp);
    float inv_std = 1.0f / sqrtf(running_var[c] + eps);
    float bn_val = (tanh_sp - running_mean[c]) * inv_std * gamma[c] + beta[c];
    output[idx] = bn_val;
}

torch::Tensor activation_bn_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    auto output = torch::empty_like(input);
    int total_elements = N * C * H * W;
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    fused_activation_bn_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        N, C, H, W
    );
    return output;
}

// CuDNN-based Conv2d implementation
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w) {
    int kernel_h = weight.size(2), kernel_w = weight.size(3);
    int output_h = (input.size(2) + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (input.size(3) + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({input.size(0), weight.size(0), output_h, output_w}, input.options());

    const float *input_ptr = input.data_ptr<float>();
    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvDesc_t conv_desc;
    cublasLtMatmulDesc_t matmul_desc;
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CROSS_CORRELATION;
    cublasLtConvTransposeMode_t transp_mode = CUBLASLT_CONVOLUTION_TRANSPPOSE_MODE_NORMAL;
    cublasLtConvDescCreate(&conv_desc, mode, transp_mode, CUBLAS_COMPUTE_32F, handle);

    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, handle);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transA, sizeof(transA));

    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_H, &stride_h, sizeof(stride_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_W, &stride_w, sizeof(stride_w));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PADDING_H, &padding_h, sizeof(padding_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PADDING_W, &padding_w, sizeof(padding_w));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_DILATION_H, &dilation_h, sizeof(dilation_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_DILATION_W, &dilation_w, sizeof(dilation_w));

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvolutionPreference_t preference;
    cublasLtConvolutionPreferenceCreate(&preference);
    cublasLtConvolutionPreferenceSetAttribute(preference, CUBLASLT_CONVOLUTION_PREFERENCE_MAX_WORKSPACE, &workspace_size, sizeof(workspace_size));

    cublasLtConvolutionHeuristic_t heuristic;
    cublasLtConvolutionHeuristicCreate(&heuristic);
    cublasLtConvolutionHeuristicSetAttribute(heuristic, CUBLASLT_CONVOLUTION_HEURISTIC_MAX_WORKSPACE, &workspace_size, sizeof(workspace_size));

    const float alpha = 1.f, beta = 0.f;
    cublasLtConvolutionForward(handle, conv_desc, matmul_desc, alpha, input_ptr, input.stride(0), input.stride(1), input.stride(2), input.stride(3),
                               weight_ptr, weight.stride(0), weight.stride(1), weight.stride(2), weight.stride(3),
                               bias_ptr, 1, output_ptr, output.stride(0), output.stride(1), output.stride(2), output.stride(3),
                               output_ptr, output.stride(0), output.stride(1), output.stride(2), output.stride(3),
                               beta, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtConvolutionHeuristicDestroy(heuristic);
    cublasLtConvolutionPreferenceDestroy(preference);
    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtConvDescDestroy(conv_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor activation_bn_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['activation_bn_cuda', 'conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        dilation_h = self.conv.dilation[0]
        dilation_w = self.conv.dilation[1]
        return fused_ops.activation_bn_cuda(
            fused_ops.conv_cuda(x, self.conv.weight, self.conv.bias, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w),
            self.bn.weight, self.bn.bias, self.bn.running_mean, self.bn.running_var, self.bn.eps
        )