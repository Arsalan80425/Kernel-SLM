import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Huber loss reduction
source = """
#include <torch/extension.h>

__global__ void huber_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements, float beta) {
    extern __shared__ float shared_sum[];
    int tid = threadIdx.x;
    int block_offset = blockIdx.x * blockDim.x;
    float local_sum = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        float error = predictions[i] - targets[i];
        float loss = (fabsf(error) <= beta) ? 0.5f * error * error : beta * (fabsf(error) - 0.5f * beta);
        local_sum += loss;
    }

    shared_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_sum[0] /= num_elements;
        *output = shared_sum[0];
    }
}

torch::Tensor huber_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta) {
    int num_elements = predictions.numel();
    torch::Tensor output = torch::empty({}, predictions.options());
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    size_t shared_mem_size = block_size * sizeof(float);

    huber_loss_kernel<<<grid_size, block_size, shared_mem_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        beta
    );

    return output;
}
"""

cpp_src = """
torch::Tensor huber_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta);
"""

# Compile and load the CUDA extension
huber_loss = load_inline(
    name='huber_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['huber_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return huber_loss.huber_loss_cuda(predictions, targets, 1.0)  # Using beta=1.0 as default