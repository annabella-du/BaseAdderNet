/*
All contributions by LY:
Copyright (c) 2020 LY
All rights reserved.
*/
#include <torch/extension.h>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) do { CHECK_CUDA(x); CHECK_CONTIGUOUS(x); } while (0)

// Defined in adder.cu
void ADDER_CONV_FUSED_GPU(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    int stride,
    int padding,
    int type);

void ADDER_BACKWARD_FUSED_GPU(
    torch::Tensor grad_y,
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor grad_w,
    torch::Tensor grad_i,
    int stride,
    int padding,
    int type);

// Python-facing wrappers
void ADDER_CONV_FUSED(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    int stride,
    int padding)
{
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    CHECK_INPUT(y);
    ADDER_CONV_FUSED_GPU(x, w, y, stride, padding, 1);
}

void ADDER_BACKWARD_FUSED(
    torch::Tensor grad_y,
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor grad_w,
    torch::Tensor grad_i,
    int stride,
    int padding)
{
    CHECK_INPUT(grad_y);
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    CHECK_INPUT(grad_w);
    CHECK_INPUT(grad_i);
    ADDER_BACKWARD_FUSED_GPU(grad_y, x, w, grad_w, grad_i, stride, padding, 1);
}

PYBIND11_MODULE(adder_cuda, m) {
    m.def("ADDER_CONV_FUSED", &ADDER_CONV_FUSED, "ADDER_CONV Fused kernel(CUDA)");
    m.def("ADDER_BACKWARD_FUSED", &ADDER_BACKWARD_FUSED, "ADDER_BACKWARD Fused kernel(CUDA)");
}