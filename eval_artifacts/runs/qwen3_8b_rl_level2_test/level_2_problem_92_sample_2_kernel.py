```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

// Fused Conv + GroupNorm + Tanh + Hardswish + Residual + LogSumExp kernel
__global__ void conv_groupnorm_act_residual_logsumexp_kernel(
    const float* input, const float* weight, const float* bias,
    const float* gamma, const float* beta, float* output,
    int N, int C, int H, int W, int kernel_size, int stride, int padding,
    int groups, float eps, int group_size, int block_size
) {
    int n = blockIdx.x / (H * W);
    int hw = blockIdx.x % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Compute output channels and group index
    int c_out = blockIdx.y;
    int g = (c_out * H * W + h * W + w) / (H * W * group_size);

    // Calculate input window indices
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;
    int input_h_end = input_h_start + kernel_size;
    int input_w_end = input_w_start + kernel_size;

    // Apply convolution and accumulate activation results
    float tanh_swish_sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = input_h_start + kh;
            int input_w = input_w_start + kw;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                int input_idx = (n * C + g * group_size + kh * W + kw) * H * W + h * W + w;
                float val = input[input_idx];
                tanh_swish_sum += val;
            }
        }
    }

    // Apply activation and residual
    float tanh_swish = tanh_swish_sum * 0.5f * (1.0f + tanh_swish_sum);
    float residual = tanh_swish_sum;

    // Perform group normalization
    float sum = 0.0f;
    for (int c = 0; c < group_size; ++c) {
        int c_in = g * group_size + c;
        int input_idx = (n * C + c_in) * H * W + h * W + w;
        sum += input[input_idx];
    }
    float mean = sum / group_size;
    float var = 0.0f;
    for (int c = 0; c < group_size; ++c) {
        int c_in = g * group_size + c;
        int input_idx = (n * C + c_in) * H * W + h * W + w;
        var += (input[input_idx] - mean) * (input[input_idx] - mean);
    }
    var /= group_size;
    float inv_std = rsqrtf(var + eps);

    // Apply group norm and activation
    float normalized = (residual - mean) * inv_std * gamma[g] + beta[g];
    normalized = tanh(normalized * 0.5f * (1.0f + tanh(normalized)));

    // Store in output
    output[(n * C + c_out) * H * W + h * W + w] = normalized;
}

// LogSumExp kernel
__global__ void logsumexp_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int n = blockIdx.x;
    int hw = blockIdx.y;
    int h = hw / W;
    int w = hw % W;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int idx = (n * C + c) * H * W + h * W + w;
        max_val = fmaxf(max_val, input[idx]);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int idx = (n * C + c) * H * W + h * W + w;
        sum += expf(input[idx] - max_val);
    }

    output[(n * C + 0) * H * W + h * W + w] = logf(sum) + max_val;
}

// CUBLASLt wrapper for conv
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                       int kernel_size, int stride, int padding, int groups) {
    auto output = torch::empty_like(input);
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    int kernel_h = kernel_size, kernel_w = kernel_size;
    int stride_h = stride, stride_w = stride;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    auto bias_scale = 1.0f;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_SCALE, &bias_scale, sizeof(bias_scale));

    auto matrixLayout = CUBLASLT_LAYOUT_COL_MAJOR;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_LAYOUT, &matrixLayout, sizeof(matrixLayout));

    auto algo = cublasLtMatmulAlgoGetHeuristic(handle, matmul_desc, input.data_ptr<float>(), weight.data_ptr<float>(),
                                               output.data_ptr<float>(), nullptr, 1,
                                               CUBLASLT_MATMUL_HEURISTIC_INIT_MAX_ITERATIONS);

    cublasLtMatmul(handle, matmul_desc, &bias_scale, input.data_ptr<float>(), weight.data_ptr<float>(),
                   output.data_ptr<float>(), output.data_ptr<float>(), nullptr,
                   output.data_ptr<float>(), 1, algo, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    return output;
}
"""

cpp_src = """
torch::Tensor conv_groupnorm_act_residual_logsumexp_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                                        torch::Tensor gamma, torch::Tensor beta, int kernel_size,
                                                        int stride, int padding, int groups, float eps);

torch::Tensor logsumexp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_groupnorm_act_residual_logsumexp_cuda', 'logsumexp_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

    def forward(self, x):
        # Get parameters
        weight = self.conv.weight
        bias = self.conv.bias
        gamma = self.group_norm.weight
        beta = self.group_norm.bias
        eps = self.group_norm.eps

        # Get kernel and