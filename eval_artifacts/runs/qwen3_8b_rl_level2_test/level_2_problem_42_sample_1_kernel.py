import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void gmp_add_bias_logsumexp_sum_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float val = input[idx];
    val += bias[c];
    output[idx] = val;
}

__global__ void logsumexp_kernel(float* input, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        max_val = fmaxf(max_val, input[idx + i * C * H * W]);
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        sum += expf(input[idx + i * C * H * W] - max_val);
    }

    float sum_exp = sum / W;
    input[idx] = logf(sum_exp) + max_val;
}

__global__ void sum_kernel(float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        sum += input[idx + i * C * H * W];
    }

    output[idx] = sum;
}

torch::Tensor gmp_add_bias_logsumexp_sum_cuda(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int total_elements = N * C * H * W;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    gmp_add_bias_logsumexp_sum_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W);

    auto output_reshaped = output.view({N, C, 1, 1});
    auto output_flattened = output_reshaped.contiguous().view({N * C});

    int grid_size_logsumexp = (N * C + block_size - 1) / block_size;
    logsumexp_kernel<<<grid_size_logsumexp, block_size>>>(output_flattened.data_ptr<float>(), N, C, H, W);

    auto output_final = output_flattened.view({N, C});

    int grid_size_sum = (N * C + block_size - 1) / block_size;
    sum_kernel<<<grid_size_sum, block_size>>>(output_final.data_ptr<float>(), output_final.data_ptr<float>(), N, C, H, W);

    return output_final * 10.0f;
}
"""

cpp_src = """
torch::Tensor gmp_add_bias_logsumexp_sum_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
gmp_cuda = load_inline(
    name='gmp_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gmp_add_bias_logsumexp_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return gmp_cuda.gmp_add_bias_logsumexp_sum_cuda(x, self.bias)