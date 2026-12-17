import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, batchnorm, bias, division, and Swish
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* matmul_out, const float* bias, float divide_value,
                                 float* output, float* running_mean, float* running_var,
                                 float eps, int N, int C) {
    extern __shared__ float sdata[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C;
    int stride = blockDim.x * gridDim.x;
    
    // Load data into shared memory
    for (int i = tid; i < total_elements; i += stride) {
        int n = i / C;
        int c = i % C;
        float val = matmul_out[i];
        val -= running_mean[c];
        val /= sqrtf(running_var[c] + eps);
        sdata[i] = val;
    }
    __syncthreads();

    // Apply bias, divide, and Swish
    for (int i = tid; i < total_elements; i += stride) {
        int n = i / C;
        int c = i % C;
        float val = sdata[i];
        val += bias[c];
        val /= divide_value;
        output[i] = val * (1.0f / (1.0f + expf(-val)));
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, torch::Tensor bias, float divide_value,
                             torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = matmul_out.size(0);
    int C = matmul_out.size(1);
    auto output = torch::empty_like(matmul_out);
    
    const int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;
    size_t shared_mem_size = N * C * sizeof(float);
    
    fused_ops_kernel<<<grid_size, block_size, shared_mem_size>>>(
        matmul_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        divide_value,
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N,
        C
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, torch::Tensor bias, float divide_value,
                             torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.divide_value = divide_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            self.matmul(x),
            self.bn.bias,
            self.divide_value,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )