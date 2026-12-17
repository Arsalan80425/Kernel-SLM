import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int Cin, int Din, int W, int H,
    int Cout, int Dout, int Wout, int Hout,
    int Sd, int Sw, int Sh,
    int Pd, int Pw, int Ph,
    int Od, int Ow, int Oh,
    bool bias_flag,
    const float* bias,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Cout * Dout * Wout * Hout) return;

    // Calculate output indices
    int batch = idx / (Cout * Dout * Wout * Hout);
    int remaining = idx % (Cout * Dout * Wout * Hout);
    int channel = remaining / (Dout * Wout * Hout);
    remaining %= (Dout * Wout * Hout);
    int depth_out = remaining / (Wout * Hout);
    remaining %= (Wout * Hout);
    int width_out = remaining / Hout;
    int height_out = remaining % Hout;

    // Calculate input indices
    int input_channel = channel * Cin / Cout;
    int group_idx = channel / (Cin / groups);
    int c_in = input_channel % (Cin / groups);

    // Calculate input start and end
    int d_start = (depth_out - Din + Sd * 2 - 2 * Pd - Od) / Sd;
    int w_start = (width_out - W + Sw * 2 - 2 * Pw - Ow) / Sw;
    int h_start = (height_out - H + Sh * 2 - 2 * Ph - Oh) / Sh;

    float sum = 0.0f;
    for (int dd = d_start; dd <= d_start + Din - 1; ++dd) {
        for (int dw = w_start; dw <= w_start + W - 1; ++dw) {
            for (int dh = h_start; dh <= h_start + H - 1; ++dh) {
                int input_d = dd * Sd + Pd;
                int input_w = dw * Sw + Pw;
                int input_h = dh * Sh + Ph;
                
                int input_idx = batch * Cin * Din * W * H + 
                               input_channel * Din * W * H + 
                               input_d * W * H + 
                               input_w * H + 
                               input_h;
                
                int weight_idx = group_idx * (Cin / groups) * Cout + 
                                c_in * Cout + 
                                depth_out * W * H + 
                                width_out * H + 
                                height_out;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (bias_flag) sum += bias[channel];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
) {
    auto sizes = input.sizes();
    int M = sizes[0], Cin = sizes[1], Din = sizes[2], W = sizes[3], H = sizes[4];
    
    auto weight_sizes = weight.sizes();
    int Cout = weight_sizes[0], Kd = weight_sizes[2], Kw = weight_sizes[3], Kh = weight_sizes[4];
    
    // Calculate output dimensions
    int Dout = (Din - 1) * stride[0] - 2 * padding[0] + output_padding[0] + 1;
    int Wout = (W - 1) * stride[1] - 2 * padding[1] + output_padding[1] + 1;
    int Hout = (H - 1) * stride[2] - 2 * padding[2] + output_padding[2] + 1;
    
    auto output = torch::empty({M, Cout, Dout, Wout, Hout}, input.options());
    
    bool bias_flag = bias.defined();
    int block_size = 256;
    int grid_size = (M * Cout * Dout * Wout * Hout + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, Cin, Din, W, H,
        Cout, Dout, Wout, Hout,
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        output_padding[0], output_padding[1], output_padding[2],
        bias_flag,
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    c10::IntArrayRef stride, c10::IntArrayRef padding, 
                                    c10::IntArrayRef output_padding, int64_t groups);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.groups = groups
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x, 
            self.conv_transpose3d.weight, 
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0), 
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.groups
        )