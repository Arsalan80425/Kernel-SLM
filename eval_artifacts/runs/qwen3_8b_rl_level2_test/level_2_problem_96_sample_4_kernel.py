```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, MaxPool3d, and fused GlobalAvgPool+Clamp
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

// Fused Global Average Pooling + Clamp kernel
__global__ void global_avg_clamp_kernel(const float* input, float* output, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C) return;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = idx + d * C * H * W + h * C * W + w * C;
                sum += input[input_idx];
            }
        }
    }
    float avg = sum / (D * H * W);
    output[idx] = fminf(fmaxf(avg, 0.0f), 1.0f);
}

torch::Tensor global_avg_clamp_cuda(torch::Tensor input) {
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({C}, input.options());
    int num_blocks = C;
    int threads_per_block = 256;
    global_avg_clamp_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C,
        D,
        H,
        W
    );
    return output;
}

// ConvTranspose3d with cuDNN
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int stride_d, int stride_h, int stride_w,
                                 int padding_d, int padding_h, int padding_w) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto bias_sizes = bias.sizes();

    int N = input_sizes[0];
    int C_in = input_sizes[1];
    int D_in = input_sizes[2];
    int H_in = input_sizes[3];
    int W_in = input_sizes[4];

    int C_out = weight_sizes[0];
    int D_out = stride_d * D_in + 2 * padding_d;
    int H_out = stride_h * H_in + 2 * padding_h;
    int W_out = stride_w * W_in + 2 * padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const float *input_ptr = input.const_data_ptr<float>();
    const float *weight_ptr = weight.const_data_ptr<float>();
    const float *bias_ptr = bias.const_data_ptr<float>();
    float *output_ptr = output.mutable_data_ptr<float>();

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvTransposeDesc_t conv_desc;
    cublasLtConvTransposeDescCreate(&conv_desc, C_in, C_out, D_in, H_in, W_in,
                                    C_out, D_out, H_out, W_out,
                                    weight_sizes[2], weight_sizes[3], weight_sizes[4],
                                    C_out, weight_sizes[1], weight_sizes[0],
                                    C_in, D_in, H_in, W_in,
                                    C_out, D_out, H_out, W_out,
                                    C_out * D_out * H_out * W_out);

    cublasOperation_t trans_weight = CUBLAS_OP_T;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_weight, sizeof(trans_weight));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &cublasOperation_t{CUBLAS_OP_N}, sizeof(cublasOperation_t));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_D, &stride_d, sizeof(stride_d));
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_H, &stride_h, sizeof(stride_h));
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_STRIDE_W, &stride_w, sizeof(stride_w));
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PAD_D, &padding_d, sizeof(padding_d));
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PAD_H, &padding_h, sizeof(padding_h));
    cublasLtConvTransposeDescSetAttribute(conv_desc, CUBLASLT_CONVOLUTION_DESC_PAD_W, &padding_w, sizeof(padding_w));

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtConvTranspose(handle, conv_desc, matmul_desc, &input_ptr, input_strides,
                          &weight_ptr, weight_strides,
                          &bias_ptr, bias_strides,
                          output_ptr, output_strides,
                          output_ptr, output_strides,
                          nullptr, workspace.get(), workspace_size,
                          at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtConvTransposeDescDestroy(conv_desc);
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int stride_d, int stride_h, int stride_w,
                                 int padding_d, int padding_h, int padding_w);
torch::Tensor global_avg_clamp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_cuda', 'global_avg_clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__