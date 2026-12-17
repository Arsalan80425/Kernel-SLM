import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

// Hardtanh kernel
__global__ void hardtanh_kernel(const float* input, float* output, float min_val, float max_val, int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        output[idx] = fmaxf(min_val, fminf(input[idx], max_val));
    }
}

// Mean kernel
__global__ void mean_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;
    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            int input_idx = n * C * H * W + c * H * W + i * W + j;
            sum += input[input_idx];
        }
    }
    sum /= (H - h) * (W - w);
    output[n * C + c] = sum;
}

// Fused ConvTranspose + MaxPool + Hardtanh + Mean + Tanh
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int maxpool_kernel, int maxpool_stride, float min_val, float max_val) {
    auto input_contig = input.contiguous();

    // ConvTranspose
    auto conv_out = torch::empty_like(input_contig);
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtConvTransposeDesc_t conv_desc;
    cublasLtConvTransposeDescCreate(&conv_desc, CUBLASLT_CONVOLUTION_TYPE_CONVOLUTION, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONV_INPUT_STRIDES, input_contig.strides().data(), sizeof(int) * 4);
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONV_OUTPUT_STRIDES, conv_out.strides().data(), sizeof(int) * 4);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSC, CUBLAS_OP_T);

    auto conv_weights = torch::empty({kernel_size, kernel_size, input_contig.size(1), conv_out.size(1)}, input_contig.options());
    auto conv_bias = torch::zeros(conv_out.size(1), input_contig.options());
    auto conv_bias_ptr = conv_bias.data_ptr<float>();

    float alpha = 1.0f, beta = 0.0f;
    int64_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvTranspose(handle, conv_desc, matmul_desc, conv_weights.data_ptr<float>(), conv_bias_ptr, conv_out.data_ptr<float>(),
                          input_contig.data_ptr<float>(), nullptr, nullptr, alpha, beta, workspace.get(), workspace_size,
                          at::cuda::getCurrentCUDAStream());

    // MaxPool
    auto maxpool_out = torch::empty_like(conv_out);
    auto maxpool_weights = torch::ones({maxpool_kernel, maxpool_kernel}, input_contig.options());
    auto maxpool_weights_ptr = maxpool_weights.data_ptr<float>();

    cublasLtConvDesc_t conv_desc_maxpool;
    cublasLtConvDescCreate(&conv_desc_maxpool, CUBLASLT_CONVOLUTION_TYPE_MAXPOOLING, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDesc_t matmul_desc_maxpool;
    cublasLtMatmulDescCreate(&matmul_desc_maxpool, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasLtConvDescSetAttribute(conv_desc_maxpool, CUBLASLT_CONV_INPUT_STRIDES, input_contig.strides().data(), sizeof(int) * 4);
    cublasLtConvDescSetAttribute(conv_desc_maxpool, CUBLASLT_CONV_OUTPUT_STRIDES, maxpool_out.strides().data(), sizeof(int) * 4);

    cublasLtMatmulDescSetAttribute(matmul_desc_maxpool, CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    cublasLtMatmulDescSetAttribute(matmul_desc_maxpool, CUBLASLT_MATMUL_DESC_TRANSC, CUBLAS_OP_T);

    float alpha_maxpool = 1.0f, beta_maxpool = 0.0f;
    cublasLtConv(handle, conv_desc_maxpool, matmul_desc_maxpool, maxpool_weights_ptr, nullptr, maxpool_out.data_ptr<float>(),
                 input_contig.data_ptr<float>(), nullptr, nullptr, alpha_maxpool, beta_maxpool, workspace.get(), workspace_size,
                 at::cuda::getCurrentCUDAStream());

    // Hardtanh
    int numel = maxpool_out.numel();
    int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;
    hardtanh_kernel<<<grid_size, block_size>>>(maxpool_out.data_ptr<float>(), maxpool_out.data_ptr<float>(), min_val, max_val, numel);

    // Mean + Tanh
    int N = maxpool_out.size(0);
    int C = maxpool_out.size(1);
    int H = maxpool_out.size(2);
    int W = maxpool_out.size(3);

    int total_elements = N * C * H * W;
    int block_size_mean = 256;
    int grid_size_mean = (total_elements + block_size_mean - 1) / block_size_mean;

    auto mean_out = torch::empty({N, C, 1, 1}, maxpool_out.options());
    mean_kernel<<<grid_size_mean, block_size_mean>>>(
        maxpool_out.data_ptr<float>(),
        mean_out.data_ptr<float>(),
        N, C, H, W
    );

    return mean_out;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int maxpool_kernel, int maxpool_stride, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )