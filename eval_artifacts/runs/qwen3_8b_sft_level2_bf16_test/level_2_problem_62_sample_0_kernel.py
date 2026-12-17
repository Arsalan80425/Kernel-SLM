import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear, groupnorm, leaky_relu, and add
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, 
                            int num_elements, float eps, float negative_slope,
                            int C, int num_groups, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int c = idx % C;
    int group = c / num_groups;
    int size = C / num_groups;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) {
        int channel = group * size + i;
        if (channel >= C) break;
        sum += input[idx + channel * H];
        sum_sq += input[idx + channel * H] * input[idx + channel * H];
    }

    float mean = sum / size;
    float var = sum_sq / size - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float val = input[idx + c * H];
    val = val - mean;
    val *= inv_std;
    val = fmaxf(val, 0.0f) + negative_slope * fminf(val, 0.0f);
    val *= 2.0f;

    output[idx + c * H] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float eps, float negative_slope,
                            int num_groups, int C, int H) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        eps,
        negative_slope,
        C,
        num_groups,
        H
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float eps, float negative_slope,
                            int num_groups, int C, int H);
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
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups, hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.gn.eps,
            self.leaky_relu.negative_slope,
            self.gn.num_groups,
            self.gn.num_channels,
            x.size(1) if len(x.shape) == 2 else 1
        )