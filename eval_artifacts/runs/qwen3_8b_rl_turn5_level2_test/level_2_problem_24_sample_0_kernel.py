import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for min and softmax
source = """
#include <torch/extension.h>

__global__ void min_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int remaining = idx % (C * H * W);
    int c = remaining / (H * W);
    int hw = remaining % (H * W);
    int h = hw / W;
    int w = hw % W;

    int input_idx = n * C * D * H * W + c * D * H * W + h * W + w;
    float min_val = INFINITY;

    switch (dim) {
        case 2:  // D dimension
            for (int d = 0; d < D; ++d) {
                min_val = fminf(min_val, input[input_idx + d * H * W * W]);
            }
            break;
        case 3:  // H dimension
            for (int h2 = 0; h2 < H; ++h2) {
                min_val = fminf(min_val, input[input_idx + h2 * W]);
            }
            break;
        case 4:  // W dimension
            for (int w2 = 0; w2 < W; ++w2) {
                min_val = fminf(min_val, input[input_idx + w2]);
            }
            break;
        default:
            min_val = input[input_idx];
    }

    output[idx] = min_val;
}

torch::Tensor min_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty({N, C, H, W}, input.options());
    int total_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        dim
    );

    return output;
}

__global__ void softmax_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    if (idx >= total_elements) return;

    int n = idx / (H * W);
    int remaining = idx % (H * W);
    int hw = remaining;
    int h = hw / W;
    int w = hw % W;

    int input_idx = n * C * H * W + h * W + w;
    float sum = 0.0f;

    for (int c = 0; c < C; ++c) {
        sum += expf(input[input_idx + c * H * W]);
    }

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    for (int c = 0; c < C; ++c) {
        float val = input[input_idx + c * H * W];
        max_val = fmaxf(max_val, val);
        sum_exp += expf(val - max_val);
    }

    float sum_exp_final = sum_exp;
    float sum_exp_final_2 = sum_exp_final;
    float sum_exp_final_3 = sum_exp_final;

    for (int c = 0; c < C; ++c) {
        float val = input[input_idx + c * H * W];
        float exp_val = expf(val - max_val);
        float prob = exp_val / sum_exp_final_3;
        output[input_idx + c * H * W] = prob;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    int total_elements = N * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_cuda(torch::Tensor input, int dim);
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_cuda', 'softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        x = self.conv(x)
        x = custom_ops.min_cuda(x, self.dim)
        x = custom_ops.softmax_cuda(x, 1)
        return x