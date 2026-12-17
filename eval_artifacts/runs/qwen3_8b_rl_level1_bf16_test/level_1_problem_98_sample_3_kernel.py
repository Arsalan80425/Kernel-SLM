import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused KL divergence computation
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int B, int D) {
    int b = blockIdx.x;
    if (b >= B) return;

    float sum = 0.0f;
    int idx = threadIdx.x;

    for (int i = idx; i < D; i += blockDim.x) {
        float p = predictions[b * D + i];
        float t = targets[b * D + i];
        sum += t * (logf(p) - p);
    }

    __shared__ float s_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    s_sum[lane] = (threadIdx.x < D) ? sum : 0.0f;
    __syncthreads();

    for (int s = 32; s > 0; s *= 2) {
        if (lane < s) {
            s_sum[lane] += s_sum[lane + s];
        }
        __syncthreads();
    }

    if (lane == 0) {
        s_sum[0] /= D;
        output[b] = s_sum[0];
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int B = predictions.size(0);
    int D = predictions.size(1);
    torch::Tensor output = torch::empty(B, predictions.options());

    const int block_size = 256;
    const int grid_size = B;

    kl_div_kernel<<<grid_size, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), B, D);

    return output.mean();
}
"""

cpp_src = """
torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_kl_div = load_inline(
    name='fused_kl_div',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['kl_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_kl_div.kl_div_cuda(predictions, targets)