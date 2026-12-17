import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, BatchNorm, Bias, Div, and Swish
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_bn_bias_div_swish_kernel(
    const float* A, const float* B, const float* bias,
    float* output, float* mean, float* var, float eps, float div_val,
    int M, int K, int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load A^T (KxM) rows into shared memory
    float* A_T = sdata;
    for (int i = tid; i < K; i += blockDim.x) {
        A_T[i * M + row] = A[i * M + row];
    }
    __syncthreads();

    // Compute sum and max of A_T row
    float sum = 0.0f;
    float max_val = -INFINITY;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += A_T[i * M + row];
        max_val = fmaxf(max_val, A_T[i * M + row]);
    }
    __syncthreads();

    // Block reduction for sum and max
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, s));
        }
        __syncthreads();
    }

    // Store mean and var
    if (tid == 0) {
        mean[row] = sum / K;
        var[row] = max_val - sum/K;
    }

    // Compute normalized and activated values
    for (int i = tid; i < N; i += blockDim.x) {
        float x = (B[i * N + row] - mean[row]) / (sqrtf(var[row] + eps) * div_val);
        x += bias[0];
        output[i * M + row] = x * __sigmoidf(x);
    }
}

torch::Tensor fused_gemm_bn_bias_div_swish_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor mean, torch::Tensor var, float eps, float div_val
) {
    int M = B.size(0), K = A.size(0), N = B.size(1);
    auto output = torch::empty({M, N}, B.options());
    
    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem_size = K * block_size * sizeof(float);
    
    fused_gemm_bn_bias_div_swish_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(),
        eps, div_val, M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_bias_div_swish_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor mean, torch::Tensor var, float eps, float div_val
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_bias_div_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value

    def forward(self, x):
        A = self.matmul.weight
        B = self.bn.weight
        mean = self.bn.running_mean
        var = self.bn.running_var
        
        # Compute fused operations
        output = fused_ops.fused_gemm_bn_bias_div_swish_cuda(
            A, B, self.bias,
            mean, var,
            self.bn.eps,
            self.divide_value
        )
        
        # Update running statistics
        self.bn.running_mean.copy_(mean)
        self.bn.running_var.copy_(var)
        
        return output