import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float subtract_value, float* output, 
                                 int N, int C, int H_in, int W_in, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int c = (idx / (H_out * W_out)) % C;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in = 2 * h_out;
    int w_in = 2 * w_out;

    float val = input[((n * C + c) * H_in + h_in) * W_in + w_in] - subtract_value;

    // HardSwish
    float hardswish = val * fmaxf(0.0f, fminf(6.0f, val + 3.0f)) / 6.0f;

    // MaxPool
    float max_val = fmaxf(hardswish, input[((n * C + c) * H_in + h_in + 1) * W_in + w_in] - subtract_value);

    // Mish
    float softplus = logf(1.0f + expf(max_val));
    float mish = max_val * tanhf(softplus);

    output[idx] = mish;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value) {
    auto sizes = input.sizes();
    int N = sizes[0];
    int C = sizes[1];
    int H_in = sizes[2];
    int W_in = sizes[3];
    int H_out = H_in / 2;
    int W_out = W_in / 2;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        subtract_value,
        output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value);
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_ops_cuda(x, self.subtract_value)