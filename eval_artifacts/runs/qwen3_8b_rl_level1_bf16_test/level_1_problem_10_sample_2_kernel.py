import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul3d_kernel(const float* A, const float* B, float* output, 
                                int N, int M, int K, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M * L) return;

    // Compute output indices
    int n = idx / (M * L);
    int remainder = idx % (M * L);
    int m = remainder / L;
    int l = remainder % L;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[n * M * K + m * K + k] * B[k * L + l];
    }
    output[n * M * L + m * L + l] = sum;
}

torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);
    
    auto output = torch::empty({N, M, L}, A.options());
    
    int total_elements = N * M * L;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    matmul3d_kernel<<<grid_size, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, M, K, L
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul3d_extension = load_inline(
    name='matmul3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A, B):
        return matmul3d_extension.matmul3d_cuda(A, B)