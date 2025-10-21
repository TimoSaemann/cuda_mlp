#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <algorithm>

#include "cuda_utils.h"     // contains cudaCheck helper macro etc.
#include "mlp.h"  // contains MLP struct, function prototypes

// -------------------------
// Small CUDA helpers (kernels)
// -------------------------

__global__ void relu_kernel(float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) x[idx] = fmaxf(0.0f, x[idx]);
}

__global__ void add_bias_kernel(float* output, const float* bias, int B, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * out_features) return;
    int o = idx % out_features;
    output[idx] += bias[o];
}

// -------------------------
// cuBLASLt cache types & globals
// keyed by (in_features, out_features, B)
// -------------------------
using ShapeKey = std::tuple<int,int,int>;

struct LtCache {
    bool ready = false;
    cublasLtHandle_t ltHandle = nullptr;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr;
    cublasLtMatrixLayout_t Bdesc = nullptr;
    cublasLtMatrixLayout_t Cdesc = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    cublasLtMatmulAlgo_t algo;
    void* dWorkspace = nullptr;
    size_t workspaceSize = 0;
};

static std::map<ShapeKey, LtCache> g_lt_cache;

// default workspace (use 1ULL<<24 for 16MiB, increase if heuristics request)
static constexpr size_t DEFAULT_WORKSPACE = 1ULL << 24;

// -------------------------
// Prepare and cache a cuBLASLt algo for a particular (in_features, out_features, B) shape.
// This will allocate workspace, create layouts, call heuristic and save the algo.
// Calling it repeatedly for the same key is safe (no-op after the first time).
// -------------------------
void prepare_lt_cached_for_shape(int in_features, int out_features, int B,
                                 cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_FAST_TF32, //CUBLAS_COMPUTE_32F
                                 cudaDataType_t scaleType = CUDA_R_32F,
                                 size_t workspaceSizeHint = DEFAULT_WORKSPACE) {
    ShapeKey key = std::make_tuple(in_features, out_features, B);
    auto it = g_lt_cache.find(key);
    if (it != g_lt_cache.end() && it->second.ready) return; // already prepared

    LtCache cache;
    // create handle and operation descriptor
    cublasLtCreate(&cache.ltHandle);
    cublasLtMatmulDescCreate(&cache.opDesc, compute_type, scaleType);

    // set transpose attributes: opA = transpose(weight), opB = no-transpose(input)
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(cache.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(cache.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    // matrix layouts (cuBLASLt views matrices as column-major)
    // We want to view A = W^T (in_features x out_features), B = input (in_features x B), C = output (out_features x B)
    cublasLtMatrixLayoutCreate(&cache.Adesc, CUDA_R_32F, in_features, out_features, in_features);
    cublasLtMatrixLayoutCreate(&cache.Bdesc, CUDA_R_32F, in_features, B, in_features);
    cublasLtMatrixLayoutCreate(&cache.Cdesc, CUDA_R_32F, out_features, B, out_features);

    // workspace / preference
    cache.workspaceSize = workspaceSizeHint;
    cudaCheck(cudaMalloc(&cache.dWorkspace, cache.workspaceSize));
    cublasLtMatmulPreferenceCreate(&cache.preference);
    cublasLtMatmulPreferenceSetAttribute(cache.preference,
                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &cache.workspaceSize,
                                         sizeof(cache.workspaceSize));

    // heuristic: ask cuBLASLt for a good algo (first match)
    cublasLtMatmulHeuristicResult_t heuristicResult;
    int returnedResults = 0;
    cublasLtMatmulAlgoGetHeuristic(cache.ltHandle,
                                   cache.opDesc,
                                   cache.Adesc, cache.Bdesc, cache.Cdesc, cache.Cdesc,
                                   cache.preference,
                                   1, &heuristicResult, &returnedResults);

    if (returnedResults == 0) {
        fprintf(stderr, "No suitable cuBLASLt heuristic found for shape (%d,%d,%d). Try increasing workspace.\n",
                in_features, out_features, B);
        // cleanup partial allocations before exit
        if (cache.dWorkspace) cudaFree(cache.dWorkspace);
        if (cache.preference) cublasLtMatmulPreferenceDestroy(cache.preference);
        if (cache.Adesc) cublasLtMatrixLayoutDestroy(cache.Adesc);
        if (cache.Bdesc) cublasLtMatrixLayoutDestroy(cache.Bdesc);
        if (cache.Cdesc) cublasLtMatrixLayoutDestroy(cache.Cdesc);
        if (cache.opDesc) cublasLtMatmulDescDestroy(cache.opDesc);
        if (cache.ltHandle) cublasLtDestroy(cache.ltHandle);
        exit(1);
    }
    cache.algo = heuristicResult.algo;
    cache.ready = true;
    g_lt_cache.emplace(key, std::move(cache));
}

// -------------------------
// Execute cached cuBLASLt matmul
// Requires that prepare_lt_cached_for_shape(...) has been called for the given shape (it will call it otherwise).
// -------------------------
void linear_forward_cublasLt_cached_shape(const float* input, const float* weight, const float* bias, float* output,
                                         int B, int in_features, int out_features) {
    ShapeKey key = std::make_tuple(in_features, out_features, B);
    if (!g_lt_cache.count(key) || !g_lt_cache[key].ready) {
        prepare_lt_cached_for_shape(in_features, out_features, B);
    }
    LtCache &cache = g_lt_cache[key];

    const float alpha = 1.0f, beta = 0.0f;

    // Run matmul: C = alpha * A * B + beta * C  (A = W^T, B = input)
    cublasLtMatmul(cache.ltHandle,
                   cache.opDesc,
                   &alpha,
                   weight, cache.Adesc,
                   input,  cache.Bdesc,
                   &beta,
                   output, cache.Cdesc,
                   output, cache.Cdesc,
                   &cache.algo,
                   cache.dWorkspace,
                   cache.workspaceSize,
                   0 /* stream */);

    // add bias (row-major broadcasting)
    int N = B * out_features;
    int block = 256;
    int grid = (N + block - 1) / block;
    add_bias_kernel<<<grid, block>>>(output, bias, B, out_features);
    cudaDeviceSynchronize();
}

// -------------------------
// Cache cleanup: destroy everything allocated per-shape
// Call once at program exit from main() after GPU work is done.
// -------------------------
void cleanup_lt_cache() {
    for (auto &kv : g_lt_cache) {
        LtCache &cache = kv.second;
        if (!cache.ready) continue;
        if (cache.dWorkspace) cudaFree(cache.dWorkspace);
        if (cache.preference) cublasLtMatmulPreferenceDestroy(cache.preference);
        if (cache.Adesc) cublasLtMatrixLayoutDestroy(cache.Adesc);
        if (cache.Bdesc) cublasLtMatrixLayoutDestroy(cache.Bdesc);
        if (cache.Cdesc) cublasLtMatrixLayoutDestroy(cache.Cdesc);
        if (cache.opDesc) cublasLtMatmulDescDestroy(cache.opDesc);
        if (cache.ltHandle) cublasLtDestroy(cache.ltHandle);
        cache.ready = false;
    }
    g_lt_cache.clear();
}

// -------------------------
// Thin wrappers used by the rest of the code
// -------------------------
void linear_forward(const float* input, const float* weight, const float* bias, float* output,
                    int B, int in_features, int out_features) {
    // choose cached cuBLASLt implementation
    linear_forward_cublasLt_cached_shape(input, weight, bias, output, B, in_features, out_features);
}

void relu(float* x, int N) {
    int block = 256;
    int grid = CEIL_DIV(N, block);
    relu_kernel<<<grid, block>>>(x, N);
    cudaCheck(cudaGetLastError());
}

// Forward for MLP (calls linear_forward twice)
void mlp_forward(MLP* model, float* input, float* hidden, float* output, int B) {
    linear_forward(input, model->w1, model->b1, hidden, B, model->in_features, model->hidden_features);
    relu(hidden, B * model->hidden_features);
    linear_forward(hidden, model->w2, model->b2, output, B, model->hidden_features, model->out_features);
}

// tiled-forward: break a big batch into tiles so hidden buffer stays small
void forward_tiled(MLP& model, float* d_input, float* d_hidden, float* d_output,
                   int Btotal, int tileB, int in_features, int out_features) {
    for (int start = 0; start < Btotal; start += tileB) {
        int thisB = std::min(tileB, Btotal - start);
        float* d_input_tile  = d_input  + start * in_features;
        float* d_output_tile = d_output + start * out_features;
        mlp_forward(&model, d_input_tile, d_hidden, d_output_tile, thisB);
    }
}
