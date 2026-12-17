import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for optimized Conv2d using cuDNN
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cudnn.h>

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          std::vector<int64_t> stride, std::vector<int64_t> padding,
                          std::vector<int64_t> dilation, int64_t groups) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto bias_sizes = bias.sizes();

    int N = input_sizes[0];
    int C_in = input_sizes[1];
    int H_in = input_sizes[2];
    int W_in = input_sizes[3];
    int C_out = weight_sizes[0];
    int H_k = weight_sizes[2];
    int W_k = weight_sizes[3];

    int H_out = (H_in + 2 * padding[0] - dilation[0] * (H_k - 1) - 1) / stride[0] + 1;
    int W_out = (W_in + 2 * padding[1] - dilation[1] * (W_k - 1) - 1) / stride[1] + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const float *input_ptr = input.contiguous().data_ptr<float>();
    const float *weight_ptr = weight.contiguous().data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cudnnHandle_t cudnn_handle = at::cuda::getCurrentCUDNNHandle();

    cudnnTensorDescriptor_t input_desc, output_desc;
    cudnnFilterDescriptor_t filter_desc;

    cudnnCreateTensorDescriptor(&input_desc);
    cudnnCreateTensorDescriptor(&output_desc);
    cudnnCreateFilterDescriptor(&filter_desc);

    cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW, input.options().dtype(), N, C_in, H_in, W_in);
    cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, output.options().dtype(), N, C_out, H_out, W_out);

    cudnnSetFilter4dDescriptor(filter_desc, CUDNN_FILTER_CONVOLUTION, CUDNN_DATA_FLOAT,
                               C_out, C_in / groups, H_k, W_k, groups, C_out, C_in / groups, H_k, W_k);

    cudnnConvolutionDescriptor_t conv_desc;
    cudnnCreateConvolutionDescriptor(&conv_desc);
    cudnnSetConvolution2dDescriptor(conv_desc, padding[0], padding[1], stride[0], stride[1],
                                    dilation[0], dilation[1], CUDNN_CONVOLUTION_MODE_CONVOLUTION, CUDNN_DATA_FLOAT);

    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    cudnnStatus_t status = cudnnConvolutionBiasActivationForward(
        cudnn_handle,
        filter_desc,
        input_desc,
        input_ptr,
        bias_ptr,
        CUDNN_BIAS_MODE_ADD,
        output_desc,
        output_ptr,
        conv_desc,
        cudnnGetTensor4dDescriptor(output_desc),
        NULL,
        data_type,
        NULL,
        data_type,
        output_ptr,
        data_type
    );

    CUDNN_ENFORCE(status);

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          std::vector<int64_t> stride, std::vector<int64_t> padding,
                          std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride = self.conv2d.stride
        padding = self.conv2d.padding
        dilation = self.conv2d.dilation
        groups = self.conv2d.groups
        return conv2d_extension.conv2d_cuda(
            x, self.conv2d.weight, self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            stride, padding, dilation, groups
        )