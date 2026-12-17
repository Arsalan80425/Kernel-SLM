import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* gemm_out, const float* subtract, float* output, int batch_size, int out_features, float* means, int in_features) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int num_elements = out_features;

    float sum = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        float val = gemm_out[batch_idx * out_features + i] - subtract[i];
        sum += val;
    }

    __shared__ float s_sum[256];
    s_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_sum[0] /= out_features;
        means[batch_idx] = s_sum[0];
    }
    __syncthreads();

    float mean_val = s_sum[0];

    for (int i = tid; i < in_features; i += blockDim.x) {
        output[batch_idx * in_features + i] = (original_x[batch_idx * in_features + i] + mean_val);
    }
}

torch::Tensor fused_forward(torch::Tensor gemm_out, torch::Tensor subtract, torch::Tensor original_x) {
    int batch_size = gemm_out.size(0);
    int out_features = gemm_out.size(1);
    int in_features = original_x.size(1);

    torch::Tensor means = torch::zeros(batch_size, torch::device(gemm_out.device()));
    torch::Tensor output = torch::empty_like(original_x);

    dim3 grid(batch_size);
    dim3 block(256);

    fused_kernel<<<grid, block>>>(
        gemm_out.data_ptr<float>(),
        subtract.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features,
        means.data_ptr<float>(),
        in_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_forward(torch::Tensor gemm_out, torch::Tensor subtract, torch::Tensor original_x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_forward'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        original_x = x.clone().detach()
        return fused_ops.fused_forward(self.gemm(x), self.gemm.bias, original_x)