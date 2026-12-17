import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D Conv + MaxPool + LogSumExp + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_max_pool_logsumexp_relu_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D_out * H_out * W_out) return;

    int n = idx / (D_out * H_out * W_out);
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int c = 0; c < C; ++c) {
        int d_end = d_start + kernel_d;
        int h_end = h_start + kernel_h;
        int w_end = w_start + kernel_w;

        if (d_end > D_in || h_end > H_in || w_end > W_in) break;

        int input_idx = n * C * D_in * H_in * W_in +
                        c * D_in * H_in * W_in +
                        d_start * H_in * W_in +
                        h_start * W_in +
                        w_start;

        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
        sum += val;
    }

    float log_sum_exp = logf(sum) - max_val;
    output[idx] = fmaxf(log_sum_exp, 0.0f);
}

torch::Tensor fused_max_pool_logsumexp_relu_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding_d - kernel_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    int total_elements = N * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_max_pool_logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_pool_logsumexp_relu_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_max_pool_logsumexp_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        k_d, k_h, k_w = self.conv.kernel_size
        s_d, s_h, s_w = self.conv.stride
        p_d, p_h, p_w = self.conv.padding
        return fused_ops.fused_max_pool_logsumexp_relu_cuda(
            x,
            k_d, k_h, k_w,
            s_d, s_h, s_w,
            p_d, p_h, p_w
        )