#include "cuda_utils.h"
#include "mlp.h"
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <string>
#include <iostream>


// -------------------------
// Main
int main(int argc, char* argv[]) {

    std::cout << "Arguments:\n";
    for (int i = 0; i < argc; i++) {
        std::cout << i << ": " << argv[i] << "\n";
    }

    if (argc < 2) {
        printf("Usage: %s weights.bin [--time] [--outdir <path>] [--B <int>] [--tileB <int>]\n", argv[0]);
        return 1;
    }

    bool do_timing = false;
    std::string outdir = ".";
    const char* weights_file = argv[1];
    int B = 16384;
    int tileB = 16384;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--time") == 0) {
            do_timing = true;
        } else if (strcmp(argv[i], "--outdir") == 0 && i + 1 < argc) {
            outdir = argv[++i];
        } else if (strcmp(argv[i], "--B") == 0 && i + 1 < argc) {
            B = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tileB") == 0 && i + 1 < argc) {
            tileB = atoi(argv[++i]);
        }
    }

    int in_features = 4096;
    int hidden_features = 16384;
    int out_features = 4096;

    MLP model;
    model.in_features = in_features;
    model.hidden_features = hidden_features;
    model.out_features = out_features;

    // ---------------- Weights ----------------
    model.w1 = (float*)malloc(in_features * hidden_features * sizeof(float));
    model.b1 = (float*)malloc(hidden_features * sizeof(float));
    model.w2 = (float*)malloc(hidden_features * out_features * sizeof(float));
    model.b2 = (float*)malloc(out_features * sizeof(float));

    FILE* f = fopen(weights_file, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open weights file: %s\n", weights_file);
        return 1;
    }
    if (fread(model.w1, sizeof(float), in_features*hidden_features, f) != in_features*hidden_features) {
        fprintf(stderr, "Error: Incomplete read of w1\n");
        fclose(f);
        return 1;
    }
    if (fread(model.b1, sizeof(float), hidden_features, f) != hidden_features) {
        fprintf(stderr, "Error: Incomplete read of b1\n");
        fclose(f);
        return 1;
    }
    if (fread(model.w2, sizeof(float), hidden_features*out_features, f) != hidden_features*out_features) {
        fprintf(stderr, "Error: Incomplete read of w2\n");
        fclose(f);
        return 1;
    }
    if (fread(model.b2, sizeof(float), out_features, f) != out_features) {
        fprintf(stderr, "Error: Incomplete read of b2\n");
        fclose(f);
        return 1;
    }
    fclose(f);
    // ---------------- Allocate GPU weights ----------------
    float *d_input, *d_output;
    float *d_w1, *d_b1, *d_w2, *d_b2;

    cudaCheck(cudaMalloc(&d_input, B*in_features*sizeof(float)));
    cudaCheck(cudaMalloc(&d_output, B*out_features*sizeof(float)));
    cudaCheck(cudaMalloc(&d_w1, in_features*hidden_features*sizeof(float)));
    cudaCheck(cudaMalloc(&d_b1, hidden_features*sizeof(float)));
    cudaCheck(cudaMalloc(&d_w2, hidden_features*out_features*sizeof(float)));
    cudaCheck(cudaMalloc(&d_b2, out_features*sizeof(float)));

    cudaCheck(cudaMemcpy(d_w1, model.w1, in_features*hidden_features*sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b1, model.b1, hidden_features*sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_w2, model.w2, hidden_features*out_features*sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b2, model.b2, out_features*sizeof(float), cudaMemcpyHostToDevice));

    // ---------------- Input ----------------
    float* h_input = (float*)malloc(B*in_features*sizeof(float));
    for (int i=0;i<B*in_features;i++) h_input[i] = i*0.1f;
    cudaCheck(cudaMemcpy(d_input, h_input, B*in_features*sizeof(float), cudaMemcpyHostToDevice));

    std::string input_path = outdir + "/input.bin";
    std::string output_path = outdir + "/output.bin";

    // Save input to binary
    FILE* fin = fopen(input_path.c_str(), "wb");
    fwrite(h_input, sizeof(float), B*in_features, fin);
    fclose(fin);

    // ---------------- Allocate tile buffer ----------------
    float *d_hidden;
    cudaCheck(cudaMalloc(&d_hidden, tileB*hidden_features*sizeof(float)));

    if (do_timing) {
        // ---------------- Warmup ----------------
        for (int i = 0; i < 5; i++) {
            forward_tiled(model, d_input, d_hidden, d_output, B, tileB, in_features, out_features);
        }
        cudaDeviceSynchronize();

        // ---------------- Timing ----------------
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        int iters = 50;
        cudaEventRecord(start);
        for (int i = 0; i < iters; i++) {
            forward_tiled(model, d_input, d_hidden, d_output, B, tileB, in_features, out_features);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        printf("[CUDA] Average forward time over %d runs: %.6f ms\n", iters, ms / iters);

        // ---------------- Cleanup ----------------
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // run forward pass
    forward_tiled(model, d_input, d_hidden, d_output, B, tileB, in_features, out_features);
    // Copy output back
    float* h_output = (float*)malloc(B*out_features*sizeof(float));
    cudaCheck(cudaMemcpy(h_output, d_output, B*out_features*sizeof(float), cudaMemcpyDeviceToHost));

    // Save to binary file
    FILE* fout = fopen(output_path.c_str(), "wb");
    fwrite(h_output, sizeof(float), B*out_features, fout);
    fclose(fout);

    free(h_output);


    // ---------------- Cleanup ----------------
    free(model.w1); free(model.b1); free(model.w2); free(model.b2);
    free(h_input);
    cudaFree(d_input); cudaFree(d_hidden); cudaFree(d_output);
    cudaFree(d_w1); cudaFree(d_b1);
    cudaFree(d_w2); cudaFree(d_b2);

    // cleanup cached cuBLASLt descriptors, workspace, and handle
    cleanup_lt_cache();

    return 0;
}
