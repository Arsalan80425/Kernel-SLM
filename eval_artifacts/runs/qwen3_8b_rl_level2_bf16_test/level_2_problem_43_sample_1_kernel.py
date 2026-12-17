import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused logsumexp + ReLU CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void logsumexp_relu_kernel(const float* input, float* output, 
                                    int batch_size, int out_channels, 
                                    int d_out, int h_out, int w_out,
                                    int input_d, int input_h, int input_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * d_out * h_out * w_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int b = idx / (out_channels * d_out * h_out * w_out);
    int rem = idx % (out_channels * d_out * h_out * w_out);
    int c = rem / (d_out * h_out * w_out);
    rem %= (d_out * h_out * w_out);
    int d = rem / (h_out * w_out);
    rem %= (h_out * w_out);
    int h = rem / w_out;
    int w = rem % w_out;

    // Calculate input window start indices
    int input_d_start = d * 2;
    int input_h_start = h * 2;
    int input_w_start = w * 2;

    // Compute sum over input channels
    float max_val = -INFINITY;
    for (int c_in = 0; c_in < input_d; ++c_in) {
        int input_idx = ((b * input_d + c_in) * input_h + input_d_start) * input_w + input_h_start * input_w + input_w_start;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    // Compute sum
    float sum = 0.0f;
    for (int c_in = 0; c_in < input_d; ++c_in) {
        int input_idx = ((b * input_d + c_in) * input_h + input_d_start) * input_w + input_h_start * input_w + input_w_start;
        sum += expf(input[input_idx] - max_val);
    }

    // Apply logsumexp and ReLU
    float val = logf(sum) + max_val;
    output[idx] = fmaxf(val, 0.0f);
}

torch::Tensor logsumexp_relu_cuda(torch::Tensor input, int input_d, int input_h, int input_w) {
    // Calculate output dimensions
    int batch_size = input.size(0);
    int out_channels = input.size(1);
    int d_out = input_d / 2;
    int h_out = input_h / 2;
    int w_out = input_w / 2;

    auto output = torch::empty({batch_size, out_channels, d_out, h_out, w_out}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_channels,
        d_out,
        h_out,
        w_out,
        input_d,
        input_h,
        input_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor logsumexp_relu_cuda(torch::Tensor input, int input_d, int input_h, int input_w);
"""

# Load the CUDA extension
logsumexp_relu = load_inline(
    name='logsumexp_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['logsumexp_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        input_d = x.size(2)
        input_h = x.size(3)
        input_w = x.size(4)
        x = logsumexp_relu.logsumexp_relu_cuda(x, input_d, input_h, input_w)
        return x