import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cmath>

__global__ void instance_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W) {
    int nc = blockIdx.x;
    int n = nc / C;
    int c = nc % C;

    int tid = threadIdx.x;
    int elements_per_thread = (H * W + blockDim.x - 1) / blockDim.x;
    int total_elements = H * W;

    for (int i = tid; i < total_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;

        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float x = input[input_idx];

        float mean = 0.0f;
        float sum_sq = 0.0f;

        for (int j = 0; j < elements_per_thread; j++) {
            int h_j = (h + j * W) / W;
            int w_j = (h + j * W) % W;
            int idx = n * C * H * W + c * H * W + h_j * W + w_j;
            float val = input[idx];
            mean += val;
            sum_sq += val * val;
        }

        mean /= total_elements;
        sum_sq /= total_elements;
        float inv_std = rsqrtf(sum_sq - mean * mean + eps);

        for (int j = 0; j < elements_per_thread; j++) {
            int h_j = (h + j * W) / W;
            int w_j = (h + j * W) % W;
            int idx = n * C * H * W + c * H * W + h_j * W + w_j;
            float val = input[idx];
            float normalized = (val - mean) * inv_std;
            output[idx] = gamma[c] * normalized + beta[c];
        }
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    int total_blocks = N * C;
    int block_size = 256;

    instance_norm_kernel<<<total_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

instance_norm_ext = load_inline(
    name='instance_norm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.inorm.weight
        beta = self.inorm.bias
        return instance_norm_ext.instance_norm_cuda(x, gamma, beta, self.inorm.eps)