import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void fused_tanh_maxpool_kernel(const float* input, float* output, int H, int W, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * W) return;

    int h = idx / W;
    int w = idx % W;

    float val = input[h * W * stride + w * stride];
    output[h * W + w] = (val > 0) ? val : 0;
}

torch::Tensor fused_tanh_maxpool_cuda(torch::Tensor input, int stride) {
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({H, W}, input.options());

    int num_elements = H * W;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_tanh_maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        H,
        W,
        stride
    );

    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + stride - 1) / stride * kernel_size;
    int W_out = (W_in + stride - 1) / stride * kernel_size;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int num_blocks = (N * C * H_out * W_out + 31) / 32;
    int block_size = 32;

    const float *A = weight.data_ptr<float>();
    const float *B = input.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const int kernel = 1;
    const int M = N * C;
    const int K = kernel_size * kernel_size;
    const int N_out = H_out * W_out;

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, C, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, C, K, K, C);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, C, N_out, N_out, C);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = std::make_unique<float[]>(workspace_size);

    cublasLtMatmul(handle, matmul_desc, A, B, C, A_desc, B_desc, C_desc, alpha, C, C_desc, beta, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtDestroy(handle);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_tanh_maxpool_cuda(torch::Tensor input, int stride);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tanh_maxpool_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = fused_ops.conv_transpose_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, 
                                          self.conv_transpose.kernel_size[0], self.conv_transpose.stride, 
                                          self.conv_transpose.padding)
        x = fused_ops.fused_tanh_maxpool_cuda(x, self.max_pool.stride)
        return x