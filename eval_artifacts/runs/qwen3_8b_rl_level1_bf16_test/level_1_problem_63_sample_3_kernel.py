import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d using cuDNN
source = """
#include <c10/cuda/CUDAMathCompat.h>
#include <cudnn.h>
#include <torch/extension.h>

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                  int stride, int padding, int dilation, int groups) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels/groups, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int out_height = (in_height + 2 * padding - dilation * (kernel_h - 1) - 1) / stride + 1;
    int out_width = (in_width + 2 * padding - dilation * (kernel_w - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    cudnnHandle_t handle;
    cudnnCreate(&handle);

    cudnnTensorDescriptor_t input_desc, output_desc;
    cudnnConvolutionDesc_t conv_desc;
    cudnnFilterDescriptor_t filter_desc;

    cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW, input.options().dtype(), 
                               batch_size, in_channels, in_height, in_width);

    cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, input.options().dtype(), 
                               batch_size, out_channels, out_height, out_width);

    cudnnSetConvolution2dDescriptor(conv_desc, CUDNN_CONVOLUTION_MODE_CROSS_CORRELATION, 
                                    stride, stride, padding, padding, dilation, dilation, 
                                    CUDNN_DATA_FLOAT);

    cudnnSetFilter4dDescriptor(filter_desc, CUDNN_FILTER_CONVOLUTION, CUDNN_DATA_FLOAT,
                               out_channels, in_channels / groups, kernel_h, kernel_w);

    cudnnConvolutionBiasActivationDesc_t conv_bias_act_desc;
    cudnnSetConvolutionBiasActivationDesc(conv_bias_act_desc, CUDNN_BIAS_ACTIVATION_BIAS_ONLY, 
                                          CUDNN_ACTIVATION_IDENTITY, nullptr);

    cudnn_conv_transpose_params_t params;
    params.handle = handle;
    params.conv_desc = conv_desc;
    params.filter_desc = filter_desc;
    params.bias_desc = conv_bias_act_desc;
    params.bias = bias.data_ptr<float>();
    params.workspace_size = 1024 * 1024;
    params.workspace = nullptr;

    auto ep = c10::cuda::getCurrentCUDAStream();

    cudnnConvTransposeForward(handle, filter_desc, weight.data_ptr<float>(),
                              input_desc, input.data_ptr<float>(),
                              bias.data_ptr<float>(),
                              conv_bias_act_desc,
                              output_desc, output.data_ptr<float>(),
                              &params);

    cudnnDestroyTensorDescriptor(input_desc);
    cudnnDestroyTensorDescriptor(output_desc);
    cudnnDestroyConvolutionDescriptor(conv_desc);
    cudnnDestroyFilterDescriptor(filter_desc);
    cudnnDestroyFilterDescriptor(filter_desc);
    cudnnDestroyConvolutionBiasActivationDescriptor(conv_bias_act_desc);
    cudnnDestroy(handle);

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                  int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
conv_transpose_extension = load_inline(
    name='conv_transpose_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        dilation = self.conv_transpose.dilation[0]
        groups = self.conv_transpose.groups
        
        return conv_transpose_extension.conv_transpose_cuda(x, weight, bias, stride, padding, dilation, groups)