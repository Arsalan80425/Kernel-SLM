import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max pooling, logsumexp, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_max_pool_logsumexp_relu_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int d_in, int h_in, int w_in,
    int k_d, k_h, k_w,
    int s_d, s_h, s_w,
    int d_out, h_out, w_out,
    int out_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * d_out * h_out * w_out) return;

    // Compute 5D output indices
    int b = idx / (out_channels * d_out * h_out * w_out);
    int rem = idx % (out_channels * d_out * h_out * w_out);
    int c = rem / (d_out * h_out * w_out);
    rem %= (d_out * h_out * w_out);
    int dd = rem / (h_out * w_out);
    rem %= (h_out * w_out);
    int hh = rem / w_out;
    int ww = rem % w_out;

    // Input window start indices
    int dd_start = dd * s_d;
    int hh_start = hh * s_h;
    int ww_start = ww * s_w;

    // Compute max along input channels
    float max_val = -INFINITY;
    for (int ic = 0; ic < in_channels; ++ic) {
        int input_idx = b * in_channels * d_in * h_in * w_in +
                        ic * d_in * h_in * w_in +
                        dd_start * h_in * w_in +
                        hh_start * w_in +
                        ww_start;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    // Compute sum of exp(max_val + input)
    float sum_exp = 0.0f;
    for (int ic = 0; ic < in_channels; ++ic) {
        int input_idx = b * in_channels * d_in * h_in * w_in +
                        ic * d_in * h_in * w_in +
                        dd_start * h_in * w_in +
                        hh_start * w_in +
                        ww_start;
        float val = input[input_idx];
        sum_exp += expf(val - max_val);
    }

    // Compute logsumexp and apply ReLU
    float logsumexp = max_val + logf(sum_exp);
    output[idx] = fmaxf(logsumexp, 0.0f);
}

torch::Tensor fused_max_pool_logsumexp_relu_cuda(
    torch::Tensor input,
    int k_d, int k_h, int k_w,
    int s_d, int s_h, int s_w
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    
    // Calculate output dimensions
    int d_out = (input.size(2) - k_d) / s_d + 1;
    int h_out = (input.size(3) - k_h) / s_h + 1;
    int w_out = (input.size(4) - k_w) / s_w + 1;
    
    auto output = torch::empty({input.size(0), 1, d_out, h_out, w_out}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_max_pool_logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2), input.size(3), input.size(4),
        k_d, k_h, k_w,
        s_d, s_h, s_w,
        d_out, h_out, w_out,
        1  // out_channels
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_pool_logsumexp_relu_cuda(torch::Tensor input, int k_d, int k_h, int k_w, int s_d, int s_h, int s_w);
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
        return fused_ops.fused_max_pool_logsumexp_relu_cuda(
            x,
            self.max_pool.kernel_size[0],
            self.max_pool.kernel_size[1],
            self.max_pool.kernel_size[2],
            self.max_pool.stride[0],
            self.max_pool.stride[1],
            self.max_pool.stride[2]
        )