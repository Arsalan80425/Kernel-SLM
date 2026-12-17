import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Softmax + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void conv_transpose_softmax_sigmoid_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int stride_input_d, int stride_input_h, int stride_input_w,
    int stride_output_d, int stride_output_h, int stride_output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    int b = idx / (out_channels * D_out * H_out * W_out);
    int rem = idx % (out_channels * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int dw = -padding_w; dw <= kernel_w - padding_w; dw++) {
        int dw_in = d_out * stride_d - dw - output_padding_d;
        if (dw_in < 0 || dw_in >= D_in) continue;

        for (int dh = -padding_h; dh <= kernel_h - padding_h; dh++) {
            int dh_in = h_out * stride_h - dh - output_padding_h;
            if (dh_in < 0 || dh_in >= H_in) continue;

            for (int dd = -padding_d; dd <= kernel_d - padding_d; dd++) {
                int dd_in = b * D_in * in_channels * H_in * W_in + c * D_in * H_in * W_in + dd_in * H_in * W_in + dh_in * W_in + dw_in;
                if (dd_in < 0 || dd_in >= D_in * H_in * W_in) continue;

                float val = input[dd_in];
                max_val = fmaxf(max_val, val);
                sum += val;
            }
        }
    }

    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float variance = 0.0f;
    for (int dw = -padding_w; dw <= kernel_w - padding_w; dw++) {
        int dw_in = d_out * stride_d - dw - output_padding_d;
        if (dw_in < 0 || dw_in >= D_in) continue;

        for (int dh = -padding_h; dh <= kernel_h - padding_h; dh++) {
            int dh_in = h_out * stride_h - dh - output_padding_h;
            if (dh_in < 0 || dh_in >= H_in) continue;

            for (int dd = -padding_d; dd <= kernel_d - padding_d; dd++) {
                int dd_in = b * D_in * in_channels * H_in * W_in + c * D_in * H_in * W_in + dd_in * H_in * W_in + dh_in * W_in + dw_in;
                if (dd_in < 0 || dd_in >= D_in * H_in * W_in) continue;

                float val = input[dd_in];
                variance += (val - mean) * (val - mean);
            }
        }
    }
    variance /= (kernel_d * kernel_h * kernel_w);

    float std_dev = sqrtf(variance);
    float normalized = (max_val - mean) / std_dev;
    float sigmoid_val = 1.0f / (1.0f + expf(-normalized));
    output[idx] = sigmoid_val;
}

torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_d - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_h - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_w - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, in_channels, D_out, H_out, W_out}, input.options());

    int total_elements = batch_size * in_channels * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_channels,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding,
        input.stride(2), input.stride(3), input.stride(4),
        output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_sigmoid_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)

    def forward(self, x):
        return conv_ext.conv_transpose_softmax_sigmoid_cuda(x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0])