import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* conv_weights, float* output, int batch_size, int in_channels, int out_channels, int input_h, int input_w, int kernel_h, int kernel_w, float subtract_value, int pool_h, int pool_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * (input_h / pool_h) * (input_w / pool_w)) return;

    // Calculate 4D output indices
    int n = idx / (out_channels * (input_h / pool_h) * (input_w / pool_w));
    int c_out = (idx / ((input_h / pool_h) * (input_w / pool_w))) % out_channels;
    int h_out = (idx / (input_w / pool_w)) % (input_h / pool_h);
    int w_out = idx % (input_w / pool_w);

    // Calculate input window start positions
    int h_start = h_out * pool_h;
    int w_start = w_out * pool_w;

    // Compute convolution sum
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= input_h || w_in >= input_w) continue;
            
            int input_idx = n * in_channels * input_h * input_w + 
                           c_out * input_h * input_w + 
                           h_in * input_w + 
                           w_in;
            sum += input[input_idx] * conv_weights[kh * kernel_w + kw];
        }
    }

    // Apply operations sequentially
    float x = sum - subtract_value;
    float hardswish = x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f;
    float pool_max = -INFINITY;
    for (int i = 0; i < pool_h; ++i) {
        for (int j = 0; j < pool_w; ++j) {
            int h_in = h_out * pool_h + i;
            int w_in = w_out * pool_w + j;
            if (h_in < input_h && w_in < input_w) {
                int input_idx = n * in_channels * input_h * input_w + 
                               c_out * input_h * input_w + 
                               h_in * input_w + 
                               w_in;
                pool_max = fmaxf(pool_max, hardswish);
            }
        }
    }
    float mish = pool_max * tanhf(softplus(pool_max));

    // Write output
    int output_idx = n * out_channels * (input_h / pool_h) * (input_w / pool_w) + 
                    c_out * (input_h / pool_h) * (input_w / pool_w) + 
                    h_out * (input_w / pool_w) + 
                    w_out;
    output[output_idx] = mish;
}

__global__ void fused_kernel_1x1(const float* input, const float* conv_weights, float* output, int batch_size, int in_channels, int out_channels, int input_h, int input_w, float subtract_value, int pool_h, int pool_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * (input_h / pool_h) * (input_w / pool_w)) return;

    // Calculate 4D output indices
    int n = idx / (out_channels * (input_h / pool_h) * (input_w / pool_w));
    int c_out = (idx / ((input_h / pool_h) * (input_w / pool_w))) % out_channels;
    int h_out = (idx / (input_w / pool_w)) % (input_h / pool_h);
    int w_out = idx % (input_w / pool_w);

    // Compute 1x1 convolution sum
    float sum = input[n * in_channels * input_h * input_w + c_out * input_h * input_w + h_out * input_w + w_out] * conv_weights[0];

    // Apply operations sequentially
    float x = sum - subtract_value;
    float hardswish = x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f;
    float pool_max = hardswish;
    for (int i = 1; i < pool_h * pool_w; ++i) {
        pool_max = fmaxf(pool_max, hardswish);
    }
    float mish = pool_max * tanhf(softplus(pool_max));

    // Write output
    int output_idx = n * out_channels * (input_h / pool_h) * (input_w / pool_w) + 
                    c_out * (input_h / pool_w) * (input_w / pool_w) + 
                    h_out * (input_w / pool_w) + 
                    w_out;
    output[output_idx] = mish;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_weights, float subtract_value, int pool_h, int pool_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = conv_weights.size(2);
    int kernel_w = conv_weights.size(3);
    int out_channels = conv_weights.size(0);
    int H_out = input_h / pool_h;
    int W_out = input_w / pool_w;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    if (kernel_h == 1 && kernel_w == 1) {
        int num_blocks = (batch_size * out_channels * H_out * W_out + 255) / 256;
        fused_kernel_1x1<<<num_blocks, 256>>>(
            input.data_ptr<float>(),
            conv_weights.data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size,
            in_channels,
            out_channels,
            input_h,
            input_w,
            subtract_value,
            pool_h,
            pool_w
        );
    } else {
        int num_blocks = (batch_size * out_channels * H_out * W_out + 255) / 256;
        fused_kernel<<<num_blocks, 256>>>(
            input.data_ptr<float>(),
            conv_weights.data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size,
            in_channels,
            out_channels,
            input_h,
            input_w,
            kernel_h,
            kernel_w,
            subtract_value,
            pool_h,
            pool_w
        );
    }
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_weights, float subtract_value, int pool_h, int pool_w);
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
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.subtract_value,
            self.pool.kernel_size[0],
            self.pool.kernel_size[1]
        )