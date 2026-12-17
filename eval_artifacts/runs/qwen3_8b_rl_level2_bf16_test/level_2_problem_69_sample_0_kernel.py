import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + HardSwish + ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor conv_transpose_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int64_t output_size) {
    auto input_sizes = input.sizes();
    auto output_sizes = input_sizes;
    output_sizes[2] = output_size;
    output_sizes[3] = output_size;

    auto input_strides = input.strides();
    auto output_strides = output_sizes;
    output_strides[3] = input_strides[3];
    output_strides[2] = input_strides[2] * output_size;
    output_strides[1] = input_strides[1] * output_size * output_size;
    output_strides[0] = input_strides[0] * output_sizes[1] * output_sizes[2] * output_sizes[3];

    auto output = torch::empty(output_sizes, input.options());

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    auto conv_desc = at::ConvTransposeFunc::get_convtranspose_desc(
        input_sizes, weight.sizes(), output_sizes,
        input_strides, weight_strides(), output_strides,
        input.options().dtype(), input.options().dtype(),
        c10::CppTypeToScalarType<float>::value,
        c10::CppTypeToScalarType<float>::value,
        c10::CppTypeToScalarType<float>::value
    );

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;

    auto operation = at::ConvTransposeFunc::get_convtranspose_op(
        handle, conv_desc, epilogue, weight.data_ptr<float>(), bias.data_ptr<float>()
    );

    operation(input.data_ptr<float>(), output.data_ptr<float>());

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int64_t output_size);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        output_size = x.size(2) * kernel_size
        return conv_ext.conv_transpose_hardswish_cuda(x, self.conv.weight, self.conv.bias, output_size)