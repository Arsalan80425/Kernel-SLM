import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, int num_elements, int D_out, int H_out, int W_out, int C_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int batch = idx / (C_out * D_out * H_out * W_out);
        int remainder = idx % (C_out * D_out * H_out * W_out);
        int channel = remainder / (D_out * H_out * W_out);
        int d_out = (remainder % (D_out * H_out * W_out)) / (H_out * W_out);
        int h_out = ((remainder % (D_out * H_out * W_out)) % (H_out * W_out)) / W_out;
        int w_out = ((remainder % (D_out * H_out * W_out)) % (H_out * W_out)) % W_out;

        int b = batch;
        int c = channel;
        int d = d_out;
        int h = h_out;
        int w = w_out;

        int bias_idx = c;
        float val = input[idx] + bias[bias_idx];
        val = val + input[idx];
        val = val * input[idx];
        val = val + input[idx];
        output[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int D_out = input.size(2);
    int H_out = input.size(3);
    int W_out = input.size(4);
    int C_out = input.size(1);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        D_out,
        H_out,
        W_out,
        C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_ops_cuda(x, self.bias)