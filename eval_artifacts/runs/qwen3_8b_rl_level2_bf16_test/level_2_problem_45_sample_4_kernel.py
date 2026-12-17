import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + Sigmoid + LogSumExp
source = """
#include <torch/extension.h>

__global__ void gemm_sigmoid_logsumexp_kernel(const float* input, const float* weight, float* output,
                                              int input_size, int hidden_size, int batch_size) {
    int sample = blockIdx.x;
    if (sample >= batch_size) return;

    const float* row_input = input + sample * input_size;
    const float* col_weight = weight;

    float sum = 0.0f;
    float max_val = -INFINITY;

    // Compute GEMM + Sigmoid + accumulate sum and max
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        float val = row_input[i] * col_weight[i];
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        sum += sigmoid_val;
        max_val = fmaxf(max_val, sigmoid_val);
    }

    // Block-wide reduction for sum and max
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __shared__ float s_max[256];
    s_max[threadIdx.x] = max_val;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[sample] = logf(s_sum[0]) - s_max[0];
    }
}

torch::Tensor gemm_sigmoid_logsumexp_cuda(torch::Tensor input, torch::Tensor weight) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty(batch_size, input.options());

    dim3 grid(batch_size);
    dim3 block(256);
    gemm_sigmoid_logsumexp_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_sigmoid_logsumexp_cuda(torch::Tensor input, torch::Tensor weight);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_sigmoid_logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return fused_ops.gemm_sigmoid_logsumexp_cuda(x, self.linear1.weight)