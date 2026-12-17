import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + Tanh using cuDNN
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cudnn_frontend.h>
#include <cudnn.h>

torch::Tensor conv_transpose_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, int groups) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto output_sizes = torch::Tensor({input_sizes[0], weight_sizes[0], (input_sizes[2] + 2*padding_h - output_padding_h)/stride_h + 1, (input_sizes[3] + 2*padding_w - output_padding_w)/stride_w + 1});

    cudnn_frontend::ConvTransposeDesc conv_desc;
    conv_desc = cudnn_frontend::ConvTransposeDesc::create(
        input_sizes, weight_sizes, output_sizes,
        cudnn_frontend::ConvTransposeDesc::Mode::CUDNN_CONVOLUTION_FWD_ALGO_CUDNN,
        cudnn_frontend::ConvTransposeDesc::ComputeType::CUDNN_CONVOLUTION_COMPUTE_TYPE_FLOAT,
        cudnn_frontend::ConvTransposeDesc::DataType::CUDNN_DATA_FLOAT,
        cudnn_frontend::ConvTransposeDesc::PoolingType::CUDNN_POOLING_NONE,
        cudnn_frontend::ConvTransposeDesc::GroupNorm::CUDNN_CONVOLUTION_GROUP_NORM_NONE,
        cudnn_frontend::ConvTransposeDesc::ConvTranspose::CUDNN_CONVOLUTION_CONVOLUTION
    );

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    auto conv_op = cudnn_frontend::ConvTransposeOperation::create(
        conv_desc,
        weight,
        bias,
        input,
        output_sizes
    );

    auto conv_exec = conv_op.compile(handle);

    auto output = torch::empty(output_sizes, input.options());

    conv_exec.run(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>());

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, int groups);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose_tanh_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias,
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.output_padding[0],
            self.conv2d.output_padding[1],
            self.conv2d.groups
        )