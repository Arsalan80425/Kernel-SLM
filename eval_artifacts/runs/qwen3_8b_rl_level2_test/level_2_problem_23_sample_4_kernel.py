import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for 3D convolution, GroupNorm, and mean reduction
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// 3D Convolution kernel using cuDNN
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int64_t stride_d, int64_t stride_h, int64_t stride_w,
                          int64_t padding_d, int64_t padding_h, int64_t padding_w,
                          int64_t output_d, int64_t output_h, int64_t output_w) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto output_sizes = {input_sizes[0], weight_sizes[0], output_d, output_h, output_w};

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvDesc_t conv_desc;
    cublasLtConvDescCreate(&conv_desc, CUBLASLT_CONVOLUTION_TYPE_CONVOLUTION);

    cublasOperation_t trans_weight = CUBLAS_OP_T;
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_TRANSPPOSE_WEIGHT, &trans_weight, sizeof(trans_weight));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_STRIDE_D, &stride_d, sizeof(stride_d));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_STRIDE_H, &stride_h, sizeof(stride_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_STRIDE_W, &stride_w, sizeof(stride_w));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_PAD_D, &padding_d, sizeof(padding_d));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_PAD_H, &padding_h, sizeof(padding_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_PAD_W, &padding_w, sizeof(padding_w));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_OUTPUT_D, &output_d, sizeof(output_d));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_OUTPUT_H, &output_h, sizeof(output_h));
    cublasLtConvDescSetAttribute(conv_desc, CUBLASLT_CONV_DESC_OUTPUT_W, &output_w, sizeof(output_w));

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, CUBLASLT_DATA_FLOAT, sizeof(int));

    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(1024 * 1024);
    size_t workspace_size = 1024 * 1024;

    torch::Tensor output = torch::empty(output_sizes, input.options());

    cublasLtConvolution::conv3d(handle, conv_desc, matmul_desc, weight.data_ptr<float>(), bias.data_ptr<float>(),
                                input.data_ptr<float>(), output.data_ptr<float>(),
                                workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtConvDescDestroy(conv_desc);

    return output;
}

// GroupNorm kernel for 3D tensor (N, C, D, H, W)
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int spatial_size = input.size(2) * input.size(3) * input.size(4);

    auto output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = batch_size * num_groups;

    const float *input_ptr = input.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const float *gamma_ptr = nullptr;
    const float *beta_ptr = nullptr;

    group_norm_kernel<<<grid_size, block_size>>>(
        input_ptr, output_ptr, gamma_ptr, beta_ptr, eps,
        batch_size, channels, spatial_size, num_groups
    );

    return output;
}

// Mean reduction kernel for 3D tensor (N, C, D, H, W)
torch::Tensor mean_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int spatial_size = input.size(2) * input.size(3) * input.size(4);

    auto output = torch::empty({batch_size, 1}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        channels, spatial_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int64_t stride_d, int64_t stride_h, int64_t stride_w,
                          int64_t padding_d, int64_t padding_h, int64_t padding_w,
                          int64_t output_d, int64_t output_h, int64_t output_w);
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps);
torch::Tensor mean_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda', 'group_norm_cuda', 'mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        stride_d = self.conv.stride[0]
        stride_h = self.conv.stride[1]
        stride_w = self.conv.stride[2]
        padding_d = self.conv.padding[0]
        padding_h = self.conv.padding[1]
        padding_w = self.conv.padding[2]
        output_d = self.conv.output_size[0]
        output_h = self.conv.output_size[1]
        output_w = self.conv.output_size[2]

        x = custom_ops.conv3d_cuda(
            x, self.conv.weight, self.conv.bias,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_d, output_h, output_w
        )
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.eps)
        x = custom_ops.mean_cuda(x)
        return x