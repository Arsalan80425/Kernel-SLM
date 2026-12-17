import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU + ReLU + BatchNorm1d
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_gelu_relu_bn_kernel(const float* input, float* output, 
                                         float scale, float shift, 
                                         float eps, float gamma, float beta, 
                                         int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        
        // Compute GELU
        float gelu = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
        
        // Apply ReLU
        gelu = fmaxf(gelu, 0.0f);
        
        // Apply BatchNorm
        float inv_std = rsqrtf(scale + eps);
        output[idx] = (gelu - shift) * gamma * inv_std + beta;
    }
}

torch::Tensor fused_gelu_relu_bn_cuda(torch::Tensor input, 
                                      torch::Tensor scale, 
                                      torch::Tensor shift, 
                                      torch::Tensor gamma, 
                                      torch::Tensor beta, 
                                      float eps) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(scale.dim() == 1, "Scale must be 1D");
    TORCH_CHECK(shift.dim() == 1, "Shift must be 1D");
    TORCH_CHECK(gamma.dim() == 1, "Gamma must be 1D");
    TORCH_CHECK(beta.dim() == 1, "Beta must be 1D");
    
    const int num_elements = input.numel();
    auto output = torch::empty_like(input);
    
    const float* scale_data = scale.data_ptr<float>();
    const float* shift_data = shift.data_ptr<float>();
    const float* gamma_data = gamma.data_ptr<float>();
    const float* beta_data = beta.data_ptr<float>();
    
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;
    
    fused_gelu_relu_bn_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale_data[0],
        shift_data[0],
        eps,
        gamma_data[0],
        beta_data[0],
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_relu_bn_cuda(torch::Tensor input, 
                                      torch::Tensor scale, 
                                      torch::Tensor shift, 
                                      torch::Tensor gamma, 
                                      torch::Tensor beta, 
                                      float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_relu_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)
    
    def forward(self, x):
        return fused_ops.fused_gelu_relu_bn_cuda(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.eps
        )