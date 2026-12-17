import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused linear, dropout, and softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_linear_dropout_softmax_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float dropout_p,
    int M,  // batch_size
    int K,  // in_features
    int N   // out_features
) {
    extern __shared__ float sdata[];
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (batch_idx >= M) return;

    // Compute linear output (without softmax)
    float val = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        val += input[batch_idx * K + k] * weight[k * N + batch_idx];
    }
    val += bias[batch_idx];

    // Apply dropout
    if (dropout_p > 0.0f) {
        if (rand() / (float)RAND_MAX < dropout_p) {
            val = 0.0f;
        } else {
            val /= (1.0f - dropout_p);
        }
    }

    // Store in shared memory
    sdata[tid] = val;
    __syncthreads();

    // Perform softmax in shared memory
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i]);
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += expf(sdata[i] - max_val);
    }
    __syncthreads();

    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N; i += blockDim.x) {
        output[batch_idx * N + i] = expf(sdata[i] - max_val) * inv_sum;
    }
}

torch::Tensor fused_linear_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float dropout_p
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem_size = 256 * sizeof(float);

    fused_linear_dropout_softmax_kernel<<<grid, block, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        dropout_p,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_dropout_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float dropout_p
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_dropout_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_linear_dropout_softmax_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.dropout.p
        )