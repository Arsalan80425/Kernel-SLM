import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int H, int W, int group_size, int num_groups, int64_t elements_per_group) {
    int group_idx = blockIdx.x;
    int64_t elements_per_group = elements_per_group;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < elements_per_group; i += blockDim.x) {
        int64_t idx = i * num_groups + group_idx;
        int n = idx / (C * H * W);
        int c = (idx / (H * W)) % C;
        int h = (idx / W) % H;
        int w = idx % W;

        if (n < N && c < C && h < H && w < W) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[input_idx];
            sum += val;
            sum_sq += val * val;
        }
    }

    __shared__ float s_sum[256], s_sum_sq[256];
    s_sum[threadIdx.x] = sum;
    s_sum_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sum_sq[threadIdx.x] += s_sum_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mean = s_sum[0] / group_size;
        float variance = (s_sum_sq[0] / group_size) - (mean * mean);
        float inv_std = rsqrtf(variance + 1e-5f);
        s_sum[0] = mean;
        s_sum_sq[0] = inv_std;
    }
    __syncthreads();

    float mean = s_sum[0];
    float inv_std = s_sum_sq[0];

    for (int i = threadIdx.x; i < elements_per_group; i += blockDim.x) {
        int64_t idx = i * num_groups + group_idx;
        int n = idx / (C * H * W);
        int c = (idx / (H * W)) % C;
        int h = (idx / W) % H;
        int w = idx % W;

        if (n < N && c < C && h < H && w < W) {
            int input_idx = n * C * H * W + c * H * W + h * W + w;
            output[input_idx] = (input[input_idx] - mean) * inv_std;
        }
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int64_t total_elements = N * C * H * W;
    int elements_per_group = total_elements / num_groups;

    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = num_groups;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        elements_per_group,
        num_groups,
        elements_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups);
"""

group_norm_extension = load_inline(
    name='group_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_norm_extension.group_norm_cuda(x, self.gn.num_groups)