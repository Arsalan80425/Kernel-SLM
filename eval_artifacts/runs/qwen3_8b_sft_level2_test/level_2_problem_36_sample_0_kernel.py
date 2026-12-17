import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input, float* output, const float* bias,
    int B, int C, int H, int W, int C2, int H2, int W2,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C2 * H2 * W2;
    if (idx >= total_elements) return;

    // Decompose index into 4D tensor dimensions
    int b = idx / (C2 * H2 * W2);
    int rem = idx % (C2 * H2 * W2);
    int c2 = rem / (H2 * W2);
    rem %= H2 * W2;
    int h2 = rem / W2;
    int w2 = rem % W2;

    // Calculate input dimensions for conv transpose
    int input_h = H + 2*padding_h - kernel_h + output_padding_h;
    int input_w = W + 2*padding_w - kernel_w + output_padding_w;

    // Compute min and sum across channels
    float min_val = FLT_MAX;
    for (int c = 0; c < C; ++c) {
        int input_idx = ((b*C + c)*input_h + h2*stride_h + output_padding_h)*input_w*stride_w + w2*stride_w + output_padding_w;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }
    float sum_val = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = ((b*C + c)*input_h + h2*stride_h + output_padding_h)*input_w*stride_w + w2*stride_w + output_padding_w;
        sum_val += input[input_idx];
    }

    // Apply GELU and add bias
    float gelu = 0.5f * sum_val * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));
    output[idx] = gelu + bias[c2];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_h, int kernel_w, 
                            int stride_h, int stride_w, int padding_h, int padding_w, 
                            int output_padding_h, int output_padding_w) {
    // Get input dimensions
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Compute output dimensions
    int H2 = (H + 2*padding_h - kernel_h + output_padding_h) / stride_h + 1;
    int W2 = (W + 2*padding_w - kernel_w + output_padding_w) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({B, 1, H2, W2}, input.options());

    // Launch kernel
    int total_elements = B * 1 * H2 * W2;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), bias.data_ptr<float>(),
        B, C, H, W, 1, H2, W2,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_h, int kernel_w, 
                            int stride_h, int stride_w, int padding_h, int padding_w, 
                            int output_padding_h, int output_padding_w);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )