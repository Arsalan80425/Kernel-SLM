import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernels for ConvTranspose2d and fused GMP
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gmp_kernel(const float* input, float* output, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    int b = idx / C;
    int c = idx % C;

    float sum = 0.0f;
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            sum += input[b * C * H * W + c * H * W + h * W + w];
        }
    }
    output[idx] = sum / (H * W);
}

torch::Tensor fused_gmp_cuda(torch::Tensor input) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    torch::Tensor output = torch::empty({B, C}, input.options());
    int num_blocks = (B * C + 256) / 256;
    fused_gmp_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W
    );
    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w) {
    int B = x.size(0);
    int C_in = x.size(1);
    int H_in = x.size(2);
    int W_in = x.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + output_padding_h;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + output_padding_w;

    auto output = torch::empty({B, C_out, H_out, W_out}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B_data = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C_data = output.data_ptr<float>();

    int M = B * C_out;
    int K = C_in * kernel_h * kernel_w;
    int N = H_out * W_out;

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, kernel_h, C_in, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, kernel_w, H_in, W_in);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, W_out, H_out, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   A, A_desc,
                   B_data, B_desc,
                   &beta,
                   C_data, C_desc,
                   C_data, C_desc,
                   nullptr,
                   workspace.get(),
                   workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gmp_cuda(torch::Tensor input);
torch::Tensor conv_transpose_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gmp_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]

        x = custom_ops.conv_transpose_cuda(x, weight, bias, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w)
        x = x * self.multiplier
        x = custom_ops.fused_gmp_cuda(x)
        return x