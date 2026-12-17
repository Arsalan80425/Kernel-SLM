import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused conv + bn + scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void scaled_add_kernel(const float* input, float* output, float scale, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale;
    }
}

torch::Tensor scaled_add_cuda(torch::Tensor input, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    scaled_add_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scale, num_elements);
    return output;
}

torch::Tensor convbn_cuda(torch::Tensor input, c10::optional<torch::Tensor> weight, c10::optional<torch::Tensor> bias, 
                           c10::optional<torch::Tensor> running_mean, c10::optional<torch::Tensor> running_var, 
                           float eps, bool training, bool affine) {
    auto output = torch::empty_like(input);
    int M = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int KH = 3;
    int KW = 3;

    const float *weight_ptr = weight ? weight->data_ptr<float>() : nullptr;
    const float *bias_ptr = affine ? (bias ? bias->data_ptr<float>() : nullptr) : nullptr;
    const float *running_mean_ptr = running_mean ? running_mean->data_ptr<float>() : nullptr;
    const float *running_var_ptr = running_var ? running_var->data_ptr<float>() : nullptr;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    if (affine) {
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        if (training) {
            epilogue = CUBLASLT_EPILOGUE_BIAS;
        } else {
            epilogue = CUBLASLT_EPILOGUE_BIAS_GELU;
        }
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    }

    const float alpha = 1.f, beta = 0.f;

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, 
                   weight_ptr, weight->size(0), 
                   input.data_ptr<float>(), input.stride(0), 
                   &beta, 
                   output.data_ptr<float>(), output.stride(0), 
                   output.data_ptr<float>(), output.stride(0), 
                   nullptr, 
                   preference, 
                   workspace.get(), workspace_size, 
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_add_cuda(torch::Tensor input, float scale);
torch::Tensor convbn_cuda(torch::Tensor input, c10::optional<torch::Tensor> weight, c10::optional<torch::Tensor> bias, 
                           c10::optional<torch::Tensor> running_mean, c10::optional<torch::Tensor> running_var, 
                           float eps, bool training, bool affine);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_add_cuda', 'convbn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return custom_ops.scaled_add_cuda(
            custom_ops.convbn_cuda(
                x, 
                self.conv.weight, 
                self.conv.bias, 
                self.bn.running_mean, 
                self.bn.running_var, 
                self.bn.eps, 
                self.training, 
                self.bn.affine
            ), 
            self.scaling_factor
        )