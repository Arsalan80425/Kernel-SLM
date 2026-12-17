import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused KL divergence
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int batch_size, int input_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        float p = predictions[batch_idx * input_size + i];
        float q = targets[batch_idx * input_size + i];
        sum += p * (logf(p) - logf(q));
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[batch_idx] = shared_sum[0];
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int input_size = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    const int block_size = 256;
    int grid_size = batch_size;

    kl_div_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
kl_div_extension = load_inline(
    name='kl_div_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['kl_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return kl_div_extension.kl_div_cuda(predictions, targets).mean()  # Use 'mean' to match 'batchmean'