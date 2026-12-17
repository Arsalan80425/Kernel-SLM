import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused kl_div CUDA kernel
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int batch_size, int num_elements) {
    extern __shared__ float sdata[];

    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    // Load predictions and targets for this batch
    float* pred = predictions + batch_idx * num_elements;
    float* target = targets + batch_idx * num_elements;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum_sq for this batch
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        float p = pred[i];
        float t = target[i];
        sum += p;
        sum_sq += p * p;
    }

    // Block reduction to compute sum and sum_sq
    __shared__ float shm_sum[256];
    __shared__ float shm_sum_sq[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shm_sum[wid] = (threadIdx.x < num_elements) ? sum : 0.0f;
    shm_sum_sq[wid] = (threadIdx.x < num_elements) ? sum_sq : 0.0f;
    __syncthreads();

    if (lane == 0) {
        shm_sum[wid] = (wid < blockDim.x / 32) ? (shm_sum[wid] + shm_sum[wid + blockDim.x / 32]) : shm_sum[wid];
        shm_sum_sq[wid] = (wid < blockDim.x / 32) ? (shm_sum_sq[wid] + shm_sum_sq[wid + blockDim.x / 32]) : shm_sum_sq[wid];
        __syncthreads();
    }

    if (wid == 0 && lane == 0) {
        shm_sum[0] += shm_sum[0];
        shm_sum_sq[0] += shm_sum_sq[0];
    }

    if (threadIdx.x == 0) {
        sdata[0] = shm_sum[0];
        sdata[1] = shm_sum_sq[0];
    } else {
        sdata[0] = 0.0f;
        sdata[1] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum_total = sdata[0];
        float sum_sq_total = sdata[1];
        float mean = sum_total / num_elements;
        float var = (sum_sq_total / num_elements) - (mean * mean);
        float kl = (sum_sq_total / num_elements) - (mean * mean) + log(var);
        output[batch_idx] = kl;
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_elements = predictions.size(1);
    auto output = torch::empty(batch_size, predictions.options());

    const int block_size = 256;
    const int grid_size = batch_size;
    size_t shared_mem_size = 2 * sizeof(float);

    kl_div_kernel<<<grid_size, block_size, shared_mem_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        num_elements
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
        return kl_div_extension.kl_div_cuda(predictions, targets)