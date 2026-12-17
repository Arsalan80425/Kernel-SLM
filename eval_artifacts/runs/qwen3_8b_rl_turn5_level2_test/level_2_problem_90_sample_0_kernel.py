import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D convolution, LeakyReLU, sum, clamp, and GELU
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* sum_tensor, float* output, 
                                 int batch_size, int in_channels, int depth, int height, int width,
                                 int kernel_d, int kernel_h, int kernel_w,
                                 int stride_d, int stride_h, int stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * depth * height * width) return;

    // Calculate 5D indices
    int b = idx / (out_channels * depth * height * width);
    int rem = idx % (out_channels * depth * height * width);
    int c = rem / (depth * height * width);
    rem %= (depth * height * width);
    int d = rem / (height * width);
    rem %= (height * width);
    int h = rem / width;
    int w = rem % width;

    // Calculate convolution output using 3D kernel
    float val = 0.0f;
    for (int kd = -kernel_d/2; kd <= kernel_d/2; ++kd) {
        for (int kh = -kernel_h/2; kh <= kernel_h/2; ++kh) {
            for (int kw = -kernel_w/2; kw <= kernel_w/2; ++kw) {
                int input_d = d + kd;
                int input_h = h + kh;
                int input_w = w + kw;
                if (input_d >= 0 && input_d < depth && input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                    val += input[b * in_channels * depth * height * width + 
                               c * depth * height * width + 
                               input_d * height * width + 
                               input_h * width + 
                               input_w];
                }
            }
        }
    }

    // Apply LeakyReLU
    val = (val >= 0) ? val : 0.2f * val;

    // Add sum_tensor and clamp
    val += sum_tensor[c];
    val = fmaxf(-1.0f, fminf(val, 1.0f));

    // Apply GELU
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor) {
    auto output = torch::empty({input.size(0), sum_tensor.size(0), 
                               input.size(2) - sum_tensor.size(0) + 1,
                               input.size(3) - sum_tensor.size(0) + 1,
                               input.size(4) - sum_tensor.size(0) + 1}, 
                              input.options());

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int depth = input.size(2);
    int height = input.size(3);
    int width = input.size(4);
    int out_channels = sum_tensor.size(0);
    int kernel_d = sum_tensor.size(0);
    int kernel_h = 1;
    int kernel_w = 1;
    int stride_d = 1;
    int stride_h = 1;
    int stride_w = 1;

    int total_elements = batch_size * out_channels * (depth - kernel_d + 1) * (height - kernel_h + 1) * (width - kernel_w + 1);
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, depth, height, width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor);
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
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.sum_tensor)