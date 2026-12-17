import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused softmax, add, scale, and sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

__global__ void fused_softmax_add_scale_sigmoid_kernel(const float* input, const float* bias, float scaling_factor, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int c = idx % C;
    int hw = idx / C;
    int h = hw / W;
    int w = hw % W;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        max_val = fmaxf(max_val, input[idx + i * H * W]);
    }
    __shared__ float shared_max;
    if (threadIdx.x == 0) {
        shared_max = max_val;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sum += expf(input[idx + i * H * W] - shared_max);
    }
    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = sum;
    }
    __syncthreads();

    float softmax_val = expf(input[idx + c * H * W] - shared_max) / shared_sum;
    float val = (softmax_val + bias[c]) * scaling_factor;
    output[idx] = 1.0f / (1.0f + expf(-val));
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int num_blocks = (N * H * W + 255) / 256;
    fused_softmax_add_scale_sigmoid_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int output_padding, bool bias) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;
    int pad_h = padding;
    int pad_w = padding;
    int out_h = (H_in + 2 * pad_h - kernel_h) / stride_h + output_padding + 1;
    int out_w = (W_in + 2 * pad_w - kernel_w) / stride_w + output_padding + 1;

    auto output = torch::empty({N, C_out, out_h, out_w}, input.options());

    const float *A = weight.data_ptr<float>();
    const float *B = input.data_ptr<float>();
    float *C = output.data_ptr<float>();
    int M = C_out;
    int K = C_in * H_in * W_in;
    int N_out = N * out_h * out_w;

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    if (bias) {
        epilogue = CUBLASLT_EPILOGUE_BIAS;
        const float *bias_ptr = nullptr;
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    } else {
        epilogue = CUBLASLT_EPILOGUE_NONE;
    }
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, kernel_h, kernel_w, kernel_w);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, kernel_w, H_in * W_in, H_in * W_in);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, kernel_h, H_in * W_in, H_in * W_in, C_out, C_out * out_h * out_w);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr, 0, at::cuda::getCurrentCUDABlasLtHandle());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtDestroy(handle);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int output_padding, bool bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = fused_ops.conv_transpose_cuda(x, self.conv_transpose.weight, self.conv_transpose.kernel_size[0], self.conv_transpose.stride, self.conv_transpose.padding, self.conv_transpose.output_padding, False)
        x = fused_ops.fused_ops_cuda(x, self.bias, self.scaling_factor)
        return x