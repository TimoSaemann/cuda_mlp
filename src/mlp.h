#pragma once
#include <cuda_runtime.h>

struct MLP {
    int in_features;
    int hidden_features;
    int out_features;
    float* w1;
    float* b1;
    float* w2;
    float* b2;
};

void mlp_forward(MLP* model, float* input, float* hidden, float* output, int B);
void forward_tiled(MLP& model, float* d_input, float* d_hidden, float* d_output,
                   int Btotal, int tileB, int in_features, int out_features);
void cleanup_lt_cache();
