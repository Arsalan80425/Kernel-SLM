import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void add_kernel(const float* input1, const float* input2, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input1[idx] + input2[idx];
    }
}

__global__ void hardswish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float temp = fmaxf(0.0f, fminf(x + 3.0f, 6.0f));
        output[idx] = x * temp / 6.0f;
    }
}

torch::Tensor add_cuda(torch::Tensor input1, torch::Tensor input2) {
    auto output = torch::empty_like(input1);
    int num_elements = input1.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    add_kernel<<<grid_size, block_size>>>(input1.data_ptr<float>(), input2.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding) {
    auto output = torch::empty_strided(
        {input.size(0), weight.size(0), input.size(2) * stride[0] + 2 * padding[0] - output_padding[0],
         input.size(3) * stride[1] + 2 * padding[1] - output_padding[1],
         input.size(4) * stride[2] + 2 * padding[2] - output_padding[2]},
        input.sizes().vec()
    );

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_OFFSET, &bias.size(0), sizeof(int64_t));

    cublasLtMatrixLayout_t weight_layout, input_layout, output_layout;
    cublasLtMatrixLayoutCreate(&weight_layout, CUDA_R_32F, weight.size(0), weight.size(1), weight.stride(0));
    cublasLtMatrixLayoutCreate(&input_layout, CUDA_R_32F, weight.size(1), input.size(1), input.stride(1));
    cublasLtMatrixLayoutCreate(&output_layout, CUDA_R_32F, weight.size(0), input.size(1), output.stride(1));

    const float alpha = 1.f, beta = 0.f;
    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   weight.data_ptr<float>(), weight_layout,
                   input.data_ptr<float>(), input_layout, &beta,
                   output.data_ptr<float>(), output_layout,
                   output.data_ptr<float>(), output_layout,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(weight_layout);
    cublasLtMatrixLayoutDestroy(input_layout);
    cublasLtMatrixLayoutDestroy(output_layout);

    return output;
}
"""

cpp_src = """
torch::Tensor add_cuda(torch::Tensor input1, torch::Tensor input2);
torch::Tensor hardswish_cuda(torch::Tensor input);
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding);
"""

# Compile and load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['add_cuda', 'hardswish_cuda', 'conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        weight = self.conv_transpose.weight
        bias = self.bias
        stride = list(self.conv_transpose.stride)
        padding = list(self.conv_transpose.padding)
        output_padding = list(self.conv_transpose.output_padding)
        x = custom_ops.conv_transpose3d_cuda(x, weight, bias, stride, padding, output_padding)
        x = custom_ops.add_cuda(x, add_input)
        x = custom_ops.hardswish_cuda(x)
        return x