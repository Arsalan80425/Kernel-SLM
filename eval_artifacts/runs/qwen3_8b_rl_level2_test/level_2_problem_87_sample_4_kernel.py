import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + Sub + Mish
source = """
#include <torch/extension.h>

__global__ void conv_sub_mish_kernel(const float* input, const float* weight, const float* bias, int H_in, int W_in, int H_out, int W_out, int kernel_h, int kernel_w, int stride_h, int stride_w, float sub1, float sub2, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (H_out * W_out);
    int rem = idx % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride_h - (kernel_h - 1) / 2;
    int w_start = w_out * stride_w - (kernel_w - 1) / 2;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }
    sum += bias[0];

    // Apply subtractions and Mish activation
    float val = (sum - sub1) - sub2;
    float softplus = logf(1.0f + expf(val));
    output[idx] = val * tanhf(softplus);
}

torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w) {
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in - kernel_h) / stride_h + 1;
    int W_out = (W_in - kernel_w) / stride_w + 1;
    auto output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());
    
    int num_elements = input.numel() / (H_in * W_in) * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        H_in, W_in, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        bias[0], bias[1],  // Assuming subtract_value_1 and subtract_value_2 are in bias tensor
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w);
"""

# Load CUDA extension
conv_extension = load_inline(
    name='conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Store subtraction values in bias tensor for kernel access
        self.bias = nn.Parameter(torch.tensor([subtract_value_1, subtract_value_2]))

    def forward(self, x):
        return conv_extension.conv_sub_mish_cuda(
            x, 
            self.conv.weight, 
            self.bias, 
            self.conv.kernel_size[0], 
            self.conv.kernel_size[1], 
            self.conv.stride[0], 
            self.conv.stride[1]
        )