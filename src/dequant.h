#pragma once
#include "weights.h"

int64_t tensor_rows(const Tensor &t);
int64_t tensor_cols(const Tensor &t);
void dequant_row(const Tensor &t, int64_t row, float *out);
void dequant_mlx_row(const Tensor &w, const Tensor &scales, const Tensor &biases, int64_t row, float *out);
void dequant_expert_row(const Tensor &w, const Tensor &scale, const float *factor, int64_t row, float *out);
