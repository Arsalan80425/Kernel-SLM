import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused 3D ConvTranspose + Softmax + Sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_softmax_sigmoid_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w,
    bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * output_d * output_h * output_w);
    int c_out = (idx / (output_d * output_h * output_w)) % out_channels;
    int d_out = (idx / (output_h * output_w)) % output_d;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d - output_padding_d;
    int h_in_start = h_out * stride_h - padding_h - output_padding_h;
    int w_in_start = w_out * stride_w - padding_w - output_padding_w;

    // Determine valid input window
    int d_in_min = max(d_in_start, 0);
    int d_in_max = min(d_in_start + kernel_d, input_d);
    int h_in_min = max(h_in_start, 0);
    int h_in_max = min(h_in_start + kernel_h, input_h);
    int w_in_min = max(w_in_start, 0);
    int w_in_max = min(w_in_start + kernel_w, input_w);

    float sum = 0.0f;

    // Compute sum of weighted inputs
    for (int dd = d_in_min; dd < d_in_max; ++dd) {
        for (int dh = h_in_min; dh < h_in_max; ++dh) {
            for (int dw = w_in_min; dw < w_in_max; ++dw) {
                int in_d = dd;
                int in_h = dh;
                int in_w = dw;
                int input_idx = n * in_channels * input_d * input_h * input_w +
                                c_out * input_d * input_h * input_w +
                                in_d * input_h * input_w +
                                in_h * input_w +
                                in_w;
                float val = input[input_idx];
                int weight_idx = c_out * kernel_d * kernel_h * kernel_w +
                                 (dd - d_in_start) * kernel_h * kernel_w +
                                 (dh - h_in_start) * kernel_w +
                                 (dw - w_in_start);
                float weight_val = weight[weight_idx];
                sum += val * weight_val;
            }
        }
    }

    // Apply bias if present
    if (has_bias) {
        sum += bias[c_out];
    }

    // Apply softmax and sigmoid
    float max_val = log(sum);
    float inv_sum = 1.0f / sum;
    output[idx] = expf((sum - max_val) * inv_sum) * inv_sum;
}

torch::Tensor fused_conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    bool has_bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);
    
    int output_d = (input_d - 1) * stride_d + kernel_d - 2 * padding_d + output_padding_d;
    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;
    
    auto output = torch::empty({batch_size, weight.size(0), output_d, output_h, output_w}, input.options());
    
    int total_elements = batch_size * weight.size(0) * output_d * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        has_bias
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    bool has_bias
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()
        self.bias = bias

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        bias = self.conv_transpose.bias if self.conv_transpose.bias is not None else None
        
        return fused_ops.fused_conv_transpose_softmax_sigmoid_cuda(
            x,
            self.conv_transpose.weight,
            bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            self.conv_transpose.bias is not None
        )