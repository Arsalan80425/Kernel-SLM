import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D Conv + Mish + Tanh
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_mish_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels,
    int out_channels, int input_D, int input_H, int input_W,
    int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W,
    int output_D, int output_H, int output_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_D * output_H * output_W) return;

    // Decompose index into output dimensions
    int n = idx / (out_channels * output_D * output_H * output_W);
    int c_out = (idx / (output_D * output_H * output_W)) % out_channels;
    int d = (idx / (output_H * output_W)) % output_D;
    int h = (idx / output_W) % output_H;
    int w = idx % output_W;

    // Calculate input window indices
    int input_d_start = d * stride_D;
    int input_h_start = h * stride_H;
    int input_w_start = w * stride_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d >= input_D) break;
        
        for (int kh = 0; kh < kernel_H; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h >= input_H) break;
            
            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w >= input_W) break;

                int input_idx = 
                    input_d * input_H * input_W +
                    input_h * input_W +
                    input_w;

                // Calculate input channel index
                int c_in = (input_idx / (input_H * input_W)) % in_channels;

                // Calculate weight index
                int weight_idx = 
                    c_out * in_channels * kernel_D * kernel_H * kernel_W +
                    c_in * kernel_D * kernel_H * kernel_W +
                    kd * kernel_H * kernel_W +
                    kh * kernel_W +
                    kw;

                float val = input[input_idx] * weight[weight_idx];
                sum += val;
            }
        }
    }

    // Apply bias and activation
    float val = sum + bias[c_out];
    float softplus = logf(1.0f + expf(val));
    float tanh_val = tanhf(softplus * val);
    output[idx] = tanh_val;
}

torch::Tensor conv_mish_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_D = input.size(2);
    int input_H = input.size(3);
    int input_W = input.size(4);

    int out_channels = weight.size(0);
    int output_D = (input_D - kernel_D) / stride_D + 1;
    int output_H = (input_H - kernel_H) / stride_H + 1;
    int output_W = (input_W - kernel_W) / stride_W + 1;

    auto output = torch::empty({batch_size, out_channels, output_D, output_H, output_W}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_mish_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels,
        out_channels, input_D, input_H, input_W,
        kernel_D, kernel_H, kernel_W, stride_D, stride_H, stride_W,
        output_D, output_H, output_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mish_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W
);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        
    def forward(self, x):
        kernel_D, kernel_H, kernel_W = self.conv.kernel_size
        stride_D, stride_H, stride_W = self.conv.stride
        return conv_ext.conv_mish_tanh_cuda(
            x, self.conv.weight, self.conv.bias,
            kernel_D, kernel_H, kernel_W, 
            stride_D, stride_H, stride_W
        )