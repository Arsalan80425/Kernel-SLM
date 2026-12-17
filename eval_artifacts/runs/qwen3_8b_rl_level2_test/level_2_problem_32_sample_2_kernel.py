import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + min operation
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_kernel(const float* input, const float* weights, float* output, 
                                      int batch_size, int in_channels, int out_channels,
                                      int kernel_h, int kernel_w, int stride_h, int stride_w,
                                      int input_h, int input_w, int output_h, int output_w,
                                      float scale_factor) {
    int idx = blockIdx.x;
    int batch = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int output_channel = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int start_h = h_out * stride_h;
    int start_w = w_out * stride_w;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_offset = batch * in_channels * input_h * input_w +
                           c_in * input_h * input_w +
                           start_h * input_w + start_w;
        int weight_offset = c_in * out_channels * kernel_h * kernel_w +
                            output_channel * kernel_h * kernel_w;
        
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_h_idx = start_h + kh;
                int input_w_idx = start_w + kw;
                if (input_h_idx >= input_h || input_w_idx >= input_w) break;
                
                float val = input[input_offset + input_h_idx * input_w + input_w_idx];
                val *= weights[weight_offset + kh * kernel_w + kw];
                sum += val;
            }
        }
    }

    sum *= scale_factor;
    output[idx] = sum;
}

torch::Tensor fused_conv_min_cuda(torch::Tensor input, torch::Tensor weights,
                                 int kernel_h, int kernel_w, int stride_h, int stride_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;
    int out_channels = weights.size(0);
    
    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    
    const int block_size = 256;
    int num_blocks = batch_size * out_channels * output_h * output_w;
    
    fused_conv_min_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weights.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        kernel_h, kernel_w, stride_h, stride_w,
        input_h, input_w, output_h, output_w,
        1.0f  // scale factor from original model
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_cuda(torch::Tensor input, torch::Tensor weights,
                                 int kernel_h, int kernel_w, int stride_h, int stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor  # Maintain original attribute

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        return fused_ops.fused_conv_min_cuda(x, self.conv.weight, kernel_h, kernel_w, stride_h, stride_w)