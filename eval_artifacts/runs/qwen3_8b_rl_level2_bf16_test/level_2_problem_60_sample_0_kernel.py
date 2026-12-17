import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// Fused Swish + HardSwish kernel
__global__ void fused_swish_hardswish_kernel(const float* input, float* output, int C, int S) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float x = input[c];
    float swish = x * (1.0f / (1.0f + expf(-S * x)));
    output[c] = swish * fminf(fmaxf(swish + 3.0f, 0.0f), 6.0f) / 6.0f;
}

torch::Tensor fused_swish_hardswish_cuda(torch::Tensor input, int S) {
    auto output = torch::empty_like(input);
    int C = input.size(1);
    int block_size = 256;
    int grid_size = (C + block_size - 1) / block_size;
    fused_swish_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), C, S);
    return output;
}

// Custom ConvTranspose3d with cuDNN
torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                   std::vector<int64_t> stride, std::vector<int64_t> padding, 
                                   std::vector<int64_t> output_padding, int groups) {
    auto input = x.contiguous();
    auto weight_contig = weight.contiguous();
    auto bias_contig = bias.contiguous();

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int stride_D = stride[0];
    int stride_H = stride[1];
    int stride_W = stride[2];

    int D_out = (D_in - 1) * stride_D + kernel_D - output_padding[0];
    int H_out = (H_in - 1) * stride_H + kernel_H - output_padding[1];
    int W_out = (W_in - 1) * stride_W + kernel_W - output_padding[2];

    int C_out = C_in * stride_D * stride_H * stride_W / kernel_D / kernel_H / kernel_W;
    int output_size = N * C_out * D_out * H_out * W_out;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const float *input_data = input.data_ptr<float>();
    const float *weight_data = weight_contig.data_ptr<float>();
    const float *bias_data = bias_contig.data_ptr<float>();
    float *output_data = output.data_ptr<float>();

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvTranspose3dDesc_t conv_desc;
    cublasLtConvTranspose3dDescCreate(&conv_desc);

    cublasOperation_t trans_input = CUBLAS_OP_T;
    cublasLtConvTranspose3dDescSetTransposeInput(conv_desc, trans_input);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetEpilogue(matmul_desc, CUBLASLT_EPILOGUE_BIAS);

    const float *bias_ptr = bias_data;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, const_cast<void*>(bias_ptr), sizeof(bias_ptr));

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvTranspose3d(handle, conv_desc, matmul_desc, 
                           weight_data, weight_contig.sizes().vec().data(), 
                           input_data, input.sizes().vec().data(),
                           output_data, output.sizes().vec().data(),
                           bias_data, nullptr, 0, nullptr,
                           workspace.get(), workspace_size,
                           at::cuda::getCurrentCUDAStream());

    return output;
}
"""

cpp_src = """
torch::Tensor fused_swish_hardswish_cuda(torch::Tensor input, int S);
torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                   std::vector<int64_t> stride, std::vector<int64_t> padding, 
                                   std::vector<int64_t> output_padding, int groups);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_swish_hardswish_cuda', 'conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        groups = self.conv_transpose.groups
        
        x = custom_ops.conv_transpose3d_cuda(x, weight, bias, stride, padding, output_padding, groups)
        x = custom_ops.fused_swish_hardswish_cuda(x, self.conv_transpose.S)
        return x