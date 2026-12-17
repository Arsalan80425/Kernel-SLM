import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose, add, min, GELU, and multiply
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, 
                                 float add_val, float multiply_val, float* output,
                                 int C_out, int H_out, int W_out, 
                                 int stride, int kernel_size, int multiplier) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * H_out * W_out) return;

    int c_out = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h_out = hw / W_out;
    int w_out = hw % W_out;

    float sum = 0.0f;
    for (int i = 0; i < multiplier; ++i) {
        int h_in = h_out * stride - i * kernel_size;
        int w_in = w_out * stride - i * kernel_size;
        if (h_in >= 0 && h_in < input->size(2) && w_in >= 0 && w_in < input->size(3)) {
            sum += input->data_ptr<float>()[c_out * input->stride(1) * input->size(2) * input->size(3) + 
                                            h_in * input->stride(2) + w_in * input->stride(3)];
        }
    }

    float val = (sum * weight[c_out]) + bias[c_out] + add_val;
    val = fmaxf(val, 0.0f);
    val = val * 0.5f * (1.0f + erff(val * 0.7071255f));
    val *= multiply_val;
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                            float add_val, float multiply_val, int stride, int kernel_size, int multiplier) {
    auto output = torch::empty_like(input);
    int C_out = weight.size(0);
    int H_out = input.size(2) * stride;
    int W_out = input.size(3) * stride;
    
    int total_elements = C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_val,
        multiply_val,
        output.data_ptr<float>(),
        C_out,
        H_out,
        W_out,
        stride,
        kernel_size,
        multiplier
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                            float add_val, float multiply_val, int stride, int kernel_size, int multiplier);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.add_value,
            self.multiply_value,
            self.conv_transpose.stride[0],
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.groups
        )