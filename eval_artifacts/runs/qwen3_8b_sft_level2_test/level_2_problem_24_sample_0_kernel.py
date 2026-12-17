import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min+softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, 
                                        int batch_size, int in_channels, 
                                        int out_channels, int D, int H, int W,
                                        int kernel_size, int kernel_volume,
                                        int dim, int num_output_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    // Calculate output indices
    int c = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Calculate input window start
    int start_d = (c / in_channels) * kernel_size;
    int start_h = h;
    int start_w = w;

    // Compute min
    float min_val = INFINITY;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int current_d = start_d + kd;
        if (current_d < D) {
            float val = input[idx + current_d * H * W * in_channels];
            min_val = fminf(min_val, val);
        }
    }

    // Compute softmax
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int current_d = start_d + kd;
        if (current_d < D) {
            float val = input[idx + current_d * H * W * in_channels];
            sum += expf(val - min_val);
        }
    }
    float inv_sum = 1.0f / sum;

    // Write output
    output[idx] = inv_sum;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, int kernel_size) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int kernel_volume = kernel_size * kernel_size * kernel_size;
    int num_output_elements = batch_size * in_channels * H * W;

    auto output = torch::empty({batch_size, in_channels, H, W}, input.options());

    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        in_channels,  // output channels same as input channels
        D,
        H,
        W,
        kernel_size,
        kernel_volume,
        dim,
        num_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_softmax_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_min_softmax_cuda(x, self.dim, self.conv.kernel_size[0])