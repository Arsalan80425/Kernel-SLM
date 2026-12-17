```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused transpose conv, Swish, group norm, and HardSwish
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cudnn.h>

#define CUBLASLT_CHECK(expr) TORCH_CHECK(expr, "cublasLt error: " #expr " failed at " __FILE__ " line " STRINGIFY(__LINE__))
#define CUDNN_CHECK(expr) TORCH_CHECK(expr, "cudnn error: " #expr " failed at " __FILE__ " line " STRINGIFY(__LINE__))

torch::Tensor transpose_conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t stride_d, int64_t stride_h, int64_t stride_w, int64_t padding_d, int64_t padding_h, int64_t padding_w, int64_t output_padding_d, int64_t output_padding_h, int64_t output_padding_w) {
    TORCH_CHECK(x.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, kD, kW)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");

    int64_t N = x.size(0);
    int64_t C_in = x.size(1);
    int64_t D_in = x.size(2);
    int64_t H_in = x.size(3);
    int64_t W_in = x.size(4);

    int64_t kD = weight.size(2);
    int64_t kW = weight.size(3);
    int64_t C_out = weight.size(0);

    int64_t D_out = (D_in - 1) * stride_d - 2 * padding_d + kD + output_padding_d;
    int64_t H_out = (H_in - 1) * stride_h - 2 * padding_h + kW + output_padding_h;
    int64_t W_out = (W_in - 1) * stride_w - 2 * padding_w + kW + output_padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    if (bias.defined()) {
        epilogue = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));
    }

    cublasLtMatrixLayout_t weight_layout, input_layout, output_layout;
    cublasLtMatrixLayoutCreate(&weight_layout, CUDA_R_32F, C_out, kW, C_out);
    cublasLtMatrixLayoutCreate(&input_layout, CUDA_R_32F, C_in, D_in, H_in * W_in);
    cublasLtMatrixLayoutCreate(&output_layout, CUDA_R_32F, C_out, D_in * H_in * W_in, C_out);

    CUBLASLT_CHECK(cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), weight_layout, x.data_ptr<float>(), input_layout, &beta, output.data_ptr<float>(), output_layout, output.data_ptr<float>(), output_layout, nullptr, 0, at::cuda::getCurrentCUDAStream()));

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(output_layout);

    return output;
}

torch::Tensor swish_hardswish_cuda(torch::Tensor x) {
    x = torch::clamp(x + 3.f, min=-3.f, max=3.f);
    x = x * x / 6.f + 1.f;
    return x * torch::sigmoid(x);
}

torch::Tensor group_norm_cuda(torch::Tensor x, int64_t num_groups, float eps) {
    TORCH_CHECK(x.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(x.size(1) % num_groups == 0, "Number of channels must be divisible by num_groups");
    TORCH_CHECK(x.is_cuda(), "Input must be CUDA tensor");

    int64_t N = x.size(0);
    int64_t C = x.size(1);
    int64_t D = x.size(2);
    int64_t H = x.size(3);
    int64_t W = x.size(4);

    int64_t channels_per_group = C / num_groups;
    auto output = torch::empty_like(x);

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtGroupNormDesc_t group_norm_desc;
    cublasLtGroupNormDescCreate(&group_norm_desc, C, D * H * W, channels_per_group, 3, CUBLASLT_EPILOGUE_BIAS);

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtGroupNormDescSetAttribute(group_norm_desc, CUBLASLT_GROUPNORM_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    if (x.has_attr("group_norm_weight")) {
        epilogue = CUBLASLT_EPILOGUE_BIAS_SCALE;
        cublasLtGroupNormDescSetAttribute(group_norm_desc, CUBLASLT_GROUPNORM_DESC_BIAS_POINTER, x.attr_get<float*>("group_norm_weight"), sizeof(float*));
        cublasLtGroupNormDescSetAttribute(group_norm_desc, CUBLASLT_GROUPNORM_DESC_SCALE_POINTER, x.attr_get<float*>("group_norm_weight"), sizeof(float*));
    }

    cublasLtMatrixLayout_t input_layout, output_layout;
    cublasLtMatrixLayoutCreate(&input_layout, CUDA_R_32F, C, D * H * W, C);
    cublasLtMatrixLayoutCreate(&output_layout, CUDA_R_32F, C, D * H * W, C);

    CUBLASLT_CHECK(cublasLtGroupNorm(handle, group_norm_desc, x.data_ptr<float>(), input_layout, output.data_ptr<float>(), output_layout, x.data_ptr<float>(), input_layout, nullptr, 0, eps, at::cuda::getCurrentCUDAStream()));

    cublasLtGroupNormDescDestroy(group_norm_desc);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(output_layout);

    return output;
}
"""

cpp_src = """
torch::Tensor transpose_conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t stride_d, int64_t stride_h, int64_t stride_w, int64_t padding_d, int64_t padding_h, int64_t padding_w, int64_t output_padding_d, int64_t output_padding_h, int64_t output_padding_w);
torch::Tensor swish_hardswish_cuda(torch::Tensor x);
torch::Tensor group_norm_cuda(torch::Tensor x, int64_t num_groups, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['transpose_conv_cuda', 'swish_hardswish_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.Conv