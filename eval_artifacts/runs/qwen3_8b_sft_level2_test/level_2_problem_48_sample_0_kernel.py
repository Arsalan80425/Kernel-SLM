import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, scaling, tanh, bias, and sigmoid
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, const float* scaling, const float* bias, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val *= scaling[idx];
        val = tanhf(val);
        val *= bias[idx];
        val = 1.0f / (1.0f + expf(-val));
        output[idx] = val;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        scaling.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor conv3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    auto output = torch::empty({x.size(0), weight.size(0), x.size(2), x.size(3), x.size(4)}, x.options());
    int M = x.size(0);
    int C_in = x.size(1);
    int D_in = x.size(2);
    int H_in = x.size(3);
    int W_in = x.size(4);
    int C_out = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = 1;
    int stride_h = 1;
    int stride_w = 1;
    int pad_d = 0;
    int pad_h = 0;
    int pad_w = 0;
    int dilation_d = 1;
    int dilation_h = 1;
    int dilation_w = 1;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvDesc_t conv_desc;
    cublasLtConvolutionMode_t mode = CUBLASLT_CONVOLUTION_MODE_CONVOLUTION;
    cublasLtConvTransposeMode_t transpose = CUBLASLT_CONVOLUTION_TRANSPOSE_MODE_NORMAL;
    cublasLtConvDescCreate(&conv_desc, mode, transpose, C_in, C_out, kernel_d, kernel_h, kernel_w,
                           stride_d, stride_h, stride_w, pad_d, pad_h, pad_w,
                           dilation_d, dilation_h, dilation_w, C_out, 1, 1);

    cublasOperation_t trans_weight = CUBLAS_OP_T;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_weight, sizeof(trans_weight));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPSILON, &1e-6f, sizeof(float));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t weight_layout, input_layout, output_layout;
    cublasLtMatrixLayoutCreate(&weight_layout, CUDA_R_32F, kernel_d, kernel_h * kernel_w, C_in);
    cublasLtMatrixLayoutCreate(&input_layout, CUDA_R_32F, C_in, D_in, H_in, W_in);
    cublasLtMatrixLayoutCreate(&output_layout, CUDA_R_32F, C_out, D_in, H_in, W_in, kernel_d * kernel_h * kernel_w);

    const float alpha = 1.f, beta = 0.f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvolutionExecute(
        handle,
        conv_desc,
        weight.data_ptr<float>(),
        weight_layout,
        x.data_ptr<float>(),
        input_layout,
        bias.data_ptr<float>(),
        nullptr,
        CUBLAS_OP_T,
        matmul_desc,
        output.data_ptr<float>(),
        output_layout,
        output.data_ptr<float>(),
        output_layout,
        alpha,
        beta,
        workspace.get(),
        workspace_size,
        at::cuda::getCurrentCUDAStream()
    );

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtConvDescDestroy(conv_desc);
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(output_layout);
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int kernel_size);
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda', 'fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = custom_ops.conv3d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        x = custom_ops.fused_activation_cuda(x, self.scaling_factor, self.bias)
        return x