import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_add_kernel(const float* input, float* output, float sum_weight, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] + sum_weight;
    }
}

torch::Tensor fused_add_cuda(torch::Tensor input, float sum_weight) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_add_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), sum_weight, num_elements);
    return output;
}

torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps) {
    int64_t num_elements = x.numel();
    int64_t size = x.size(0);
    int64_t channels = x.size(1);
    int64_t spatial = x.numel() / (size * channels);

    auto mean = torch::empty({channels, spatial}, x.options());
    auto var = torch::empty({channels, spatial}, x.options());

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS_GELU;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_GELU_POINTER, nullptr, sizeof(float*));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, channels, spatial, channels);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, spatial, size, spatial);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, channels, size, channels);

    float alpha = 1.f, beta = 0.f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor x, std::vector<int64_t> kernel_size) {
    int64_t batch_size = x.size(0);
    int64_t channels = x.size(1);
    int64_t depth = x.size(2);
    int64_t height = x.size(3);
    int64_t width = x.size(4);

    int64_t k_d = kernel_size[0];
    int64_t k_h = kernel_size[1];
    int64_t k_w = kernel_size[2];

    int64_t output_depth = (depth - k_d) / 2 + 1;
    int64_t output_height = (height - k_h) / 2 + 1;
    int64_t output_width = (width - k_w) / 2 + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, x.options());

    const int block_size = 256;
    int grid_size = (batch_size * channels * output_depth * output_height * output_width + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        depth,
        height,
        width,
        k_d,
        k_h,
        k_w,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_add_cuda(torch::Tensor input, float sum_weight);
torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor x, std::vector<int64_t> kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_add_cuda', 'layer_norm_cuda', 'avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = fused_ops.fused_add_cuda(x, self.sum_weight.item())
        x = fused_ops.layer_norm_cuda(x, self.norm.weight, self.norm.bias, self.norm.eps)
        x = fused_ops.avg_pool3d_cuda(x, self.avg_pool.kernel_size)
        return x