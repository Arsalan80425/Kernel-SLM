import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused softmax + sigmoid and optimized conv transpose
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cublasLt_ext.h>

// Fused softmax + sigmoid kernel
__global__ void softmax_sigmoid_kernel(const float* input, float* output, int N, int C, int L, int W, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * L * W * H + c * L * W * H + h * W + w;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * L * W * H + c * L * W * H + h * W + w;
        sum += expf(input[input_idx] - max_val);
    }

    float inv_sum = 1.0f / sum;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * L * W * H + c * L * W * H + h * W + w;
        float val = expf(input[input_idx] - max_val) * inv_sum;
        int output_idx = n * C * L * W * H + c * L * W * H + h * W + w;
        output[output_idx] = val > 0 ? logf(val) : 0.0f;
    }
}

torch::Tensor softmax_sigmoid_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    int W = input.size(3);
    int H = input.size(4);

    auto output = torch::empty_like(input);
    int total = N * H * W;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, L, W, H
    );

    return output;
}

// Optimized ConvTranspose3d using cuDNN
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                   std::vector<int64_t> stride, std::vector<int64_t> padding, 
                                   std::vector<int64_t> output_padding, bool use_bias) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();

    int N = input_sizes[0];
    int C_in = input_sizes[1];
    int D_in = input_sizes[2];
    int H_in = input_sizes[3];
    int W_in = input_sizes[4];

    int kernel_D = weight_sizes[2];
    int kernel_H = weight_sizes[3];
    int kernel_W = weight_sizes[4];

    int stride_D = stride[0];
    int stride_H = stride[1];
    int stride_W = stride[2];

    int padding_D = padding[0];
    int padding_H = padding[1];
    int padding_W = padding[2];

    int output_D = (D_in - 1) * stride_D + kernel_D - 2 * padding_D + output_padding[0];
    int output_H = (H_in - 1) * stride_H + kernel_H - 2 * padding_H + output_padding[1];
    int output_W = (W_in - 1) * stride_W + kernel_W - 2 * padding_W + output_padding[2];

    auto output = torch::empty({N, weight_sizes[0], output_D, output_H, output_W}, input.options());

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtConvTranspose3dDesc_t conv_desc;
    cublasLtConvTranspose3dDescCreate(&conv_desc);

    cublasLtConvTranspose3dDescSetStrides(conv_desc, 
        input_strides(input_sizes),
        weight_strides(weight_sizes),
        output_strides(output_sizes(output)),
        input_sizes[2], input_sizes[3], input_sizes[4],  // input spatial sizes
        weight_sizes[2], weight_sizes[3], weight_sizes[4],  // kernel spatial sizes
        stride_D, stride_H, stride_W,  // stride
        padding_D, padding_H, padding_W,  // padding
        output_padding[0], output_padding[1], output_padding[2],  // output_padding
        1, 1, 1, 1,  // group
        CUDNN_DATA_FLOAT
    );

    auto epilogue = use_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_NONE;
    cublasLtConvTranspose3dDescSetEpilogue(conv_desc, epilogue);

    auto alpha = scalar_t(1.0f);
    auto beta = scalar_t(0.0f);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUDNN_BIAS_TYPE_ELEMENTWISE, CUDNN_PRECISION_64_FUSED, CUDNN_DATA_FLOAT);
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_ALPHA, &alpha, sizeof(alpha));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BETA, &beta, sizeof(beta));

    const float* bias_ptr = use_bias ? bias.data_ptr<float>() : nullptr;

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, input.data_ptr<float>(), nullptr, 
                   weight.data_ptr<float>(), bias_ptr, &beta, output.data_ptr<float>(), 
                   output.data_ptr<float>(), 
                   output.data_ptr<float>(), 
                   0, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_sigmoid_cuda(torch::Tensor input);
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                   std::vector<int64_t> stride, std::vector<int64_t> padding, 
                                   std::vector<int64_t> output_padding, bool use_bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_sigmoid_cuda', 'conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        use_bias = self.conv_transpose.bias is not None
        
        x = fused_ops.conv_transpose3d_cuda(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias if use_bias else torch.empty(0), 
            stride, 
            padding, 
            output_padding, 
            use_bias
        )
        x = fused_ops.softmax_sigmoid_cuda(x)
        return x