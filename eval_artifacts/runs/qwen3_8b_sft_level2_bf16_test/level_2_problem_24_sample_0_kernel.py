import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for Conv3d + min + softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, 
                                        int batch_size, int in_channels, int D, 
                                        int H, int W, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * in_channels * H * W;
    if (idx >= total_elements) return;

    int b = idx / (in_channels * H * W);
    int remainder = idx % (in_channels * H * W);
    int c = remainder / (H * W);
    int hw = remainder % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int d = 0; d < kernel_size; ++d) {
        int input_idx = b * in_channels * D * H * W + 
                        c * D * H * W + 
                        d * H * W + 
                        h * W + w;
        min_val = fminf(min_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        int input_idx = b * in_channels * D * H * W + 
                        c * D * H * W + 
                        d * H * W + 
                        h * W + w;
        sum += expf(input[input_idx] - min_val);
    }
    
    output[idx] = sum > 0 ? logf(sum) : 0.0f;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    int total_elements = batch_size * in_channels * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, D, H, W, kernel_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        x = self.conv(x)
        kernel_size = self.conv.kernel_size[0]
        return fused_ops.fused_min_softmax_cuda(x, kernel_size)