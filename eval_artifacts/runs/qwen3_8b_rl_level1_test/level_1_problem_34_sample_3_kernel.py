import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused instance normalization
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, 
                                     int B, int C, int H, int W, float eps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B * C * H * W) return;

    // Calculate channel and spatial indices
    int c = (index / (H * W)) % C;
    int hw = index % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Compute mean and variance for current channel
    float mean = 0.0f, var = 0.0f;
    for(int b=0; b<B; ++b) {
        int input_idx = b * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        mean += val;
        var += val * val;
    }
    mean /= B;
    var = (var / B) - (mean * mean);

    // Normalize and apply affine transform
    float inv_std = rsqrtf(var + eps);
    for(int b=0; b<B; ++b) {
        int input_idx = b * C * H * W + c * H * W + h * W + w;
        int output_idx = b * C * H * W + c * H * W + h * W + w;
        
        float normalized = (input[input_idx] - mean) * inv_std;
        output[output_idx] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    torch::Tensor output = torch::empty_like(input);
    int total_elements = B * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    instance_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W, eps
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
instance_norm_cuda = load_inline(
    name='instance_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm_cuda.instance_norm_cuda(
            x,
            self.inorm.weight,
            self.inorm.bias,
            self.inorm.eps
        )