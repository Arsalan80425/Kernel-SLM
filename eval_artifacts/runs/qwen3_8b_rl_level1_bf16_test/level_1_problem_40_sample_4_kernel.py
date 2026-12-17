import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused LayerNorm
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                 int N, int C, int H, int W, float eps, float* mean, float* var) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int h = threadIdx.y; h < H; h += blockDim.y) {
        for (int w = threadIdx.x; w < W; w += blockDim.x) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[input_idx];
            sum += val;
            sum_sq += val * val;
        }
    }

    __shared__ float s_mean, s_var;

    if (threadIdx.y == 0 && threadIdx.x == 0) {
        float total_sum = sum / (H * W);
        float total_sum_sq = sum_sq / (H * W);
        s_mean = total_sum;
        s_var = (total_sum_sq - total_sum * total_sum) + eps;
        s_var = rsqrtf(s_var);
    }

    __syncthreads();

    float normalized_val = (input[idx] - s_mean) * s_var;
    output[idx] = normalized_val * weight[c] + bias[c];
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    auto input_contig = input.contiguous();
    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);

    auto output = torch::empty_like(input_contig);
    float* mean = nullptr, *var = nullptr;

    const int block_size = 16;
    dim3 grid((N * C + block_size - 1) / block_size, 1, 1);
    dim3 block(block_size, 16, 1);

    layer_norm_kernel<<<grid, block>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, H, W,
        eps,
        mean, var
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Load the CUDA extension
layer_norm_extension = load_inline(
    name='layer_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm_extension.layer_norm_cuda(
            x, self.ln.weight, self.ln.bias, self.ln.eps
        )