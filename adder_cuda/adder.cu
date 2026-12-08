#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BM 64
#define BN 128
#define BK 16
#define TM 4
#define TN 8

#define CEIL_DIV(m,n) ( (m) + (n) - 1 ) / (n)

// Safe HardTanh as device function (avoids macro operator-precedence bugs)
__device__ __forceinline__ float hard_tanh(float x) {
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

// --- Highly Optimized Fused Adder Convolution Kernel ---
template<int type>
__global__ void __launch_bounds__(256) CONV_Fused_Final_Kernel(
    const float* __restrict__ X, // (N, Ci, Hi, Wi)
    const float* __restrict__ W, // (Co, Ci, K, K)
    float* __restrict__ output,  // (Co, N*Ho*Wo)
    const int num_n, const int num_ci, const int num_hi, const int num_wi,
    const int num_co, const int kernel_k, const int num_ho, const int num_wo,
    const int stride, const int padding)
{
    __shared__ float s_W[2][BK][BM + 1];
    __shared__ float s_X[2][BK][BN + 1];

    float r_C[TM][TN];
    #pragma unroll
    for(int i=0; i<TM; ++i) for(int j=0; j<TN; ++j) r_C[i][j] = 0.0f;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int bx = blockIdx.x;
    int by = blockIdx.y;

    int w_base = bx * BM;
    int x_base = by * BN;

    int total_hw = num_ho * num_wo;
    int CiKK = num_ci * kernel_k * kernel_k;

    int n_load[4], ho_load[4], wo_load[4];
    int l_x_col_base = (tid % 32) * 4;
    #pragma unroll
    for(int k=0; k<4; k++) {
        int c = x_base + l_x_col_base + k;
        if (c < num_n * total_hw) {
            n_load[k] = c / total_hw;
            int hw = c % total_hw;
            ho_load[k] = hw / num_wo;
            wo_load[k] = hw % num_wo;
        } else {
            n_load[k] = -1;
        }
    }

    auto load_x_tile = [&](int tile_idx, int k_start) {
        int l_x_row = tid / 32;
        #pragma unroll
        for(int p=0; p<2; p++) {
            int cur_r = l_x_row + p * 8;
            int global_r = k_start + cur_r;
            #pragma unroll
            for(int k=0; k<4; k++) {
                if (global_r < CiKK && n_load[k] != -1) {
                    int ci = global_r / (kernel_k * kernel_k);
                    int rem = global_r % (kernel_k * kernel_k);
                    int hi = ho_load[k] * stride + rem / kernel_k - padding;
                    int wi = wo_load[k] * stride + rem % kernel_k - padding;
                    if (hi >= 0 && hi < num_hi && wi >= 0 && wi < num_wi)
                        s_X[tile_idx][cur_r][l_x_col_base + k] = X[((n_load[k] * num_ci + ci) * num_hi + hi) * num_wi + wi];
                    else
                        s_X[tile_idx][cur_r][l_x_col_base + k] = 0.0f;
                } else {
                    s_X[tile_idx][cur_r][l_x_col_base + k] = 0.0f;
                }
            }
        }
    };

    auto load_w_tile = [&](int tile_idx, int k_start) {
        int l_w_row = tid / 4;
        int l_w_col = (tid % 4) * 4;
        if (w_base + l_w_row < num_co && k_start + l_w_col < CiKK) {
            float4 w_vec = reinterpret_cast<const float4*>(&W[(w_base + l_w_row) * CiKK + k_start + l_w_col])[0];
            s_W[tile_idx][l_w_col+0][l_w_row] = w_vec.x;
            s_W[tile_idx][l_w_col+1][l_w_row] = w_vec.y;
            s_W[tile_idx][l_w_col+2][l_w_row] = w_vec.z;
            s_W[tile_idx][l_w_col+3][l_w_row] = w_vec.w;
        } else {
            #pragma unroll
            for(int k=0; k<4; k++) if(l_w_col+k < BK) s_W[tile_idx][l_w_col+k][l_w_row] = 0.0f;
        }
    };

    load_w_tile(0, 0);
    load_x_tile(0, 0);
    __syncthreads();

    int write_idx = 1, read_idx = 0;
    for (int k_outer = BK; k_outer < CiKK; k_outer += BK) {
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float rW[TM], rX[TN];
            #pragma unroll
            for (int i=0; i<TM; i++) rW[i] = s_W[read_idx][k][ty + i*16];
            #pragma unroll
            for (int j=0; j<TN; j++) rX[j] = s_X[read_idx][k][tx + j*16];
            #pragma unroll
            for (int i=0; i<TM; i++) {
                #pragma unroll
                for (int j=0; j<TN; j++) r_C[i][j] -= fabsf(rW[i] - rX[j]);
            }
        }
        load_w_tile(write_idx, k_outer);
        load_x_tile(write_idx, k_outer);
        __syncthreads();
        read_idx = 1 - read_idx; write_idx = 1 - write_idx;
    }

    #pragma unroll
    for (int k = 0; k < BK; k++) {
        float rW[TM], rX[TN];
        #pragma unroll
        for (int i=0; i<TM; i++) rW[i] = s_W[read_idx][k][ty + i*16];
        #pragma unroll
        for (int j=0; j<TN; j++) rX[j] = s_X[read_idx][k][tx + j*16];
        #pragma unroll
        for (int i=0; i<TM; i++) for (int j=0; j<TN; j++) r_C[i][j] -= fabsf(rW[i] - rX[j]);
    }

    #pragma unroll
    for (int i=0; i<TM; i++) {
        int oc = w_base + ty + i*16;
        if (oc < num_co) {
            #pragma unroll
            for (int j=0; j<TN; j++) {
                int n_hw = x_base + tx + j*16;
                if (n_hw < num_n * total_hw) output[oc * (num_n * total_hw) + n_hw] = r_C[i][j];
            }
        }
    }
}

// --- Combined Backward Kernel ---
// One block per (oc, k_idx).
// Block-level reduction for grad_W (no atomicAdd contention).
// atomicAdd for grad_X (hardware-accelerated on sm_75+).
__global__ void CONV_Backward_Combined_Kernel(
    const float* __restrict__ G,      // (Co, N*Ho*Wo)
    const float* __restrict__ X,      // (N, Ci, Hi, Wi)
    const float* __restrict__ W,      // (Co, Ci*K*K)
    float* __restrict__ grad_W,       // (Co, Ci*K*K)
    float* __restrict__ grad_X,       // (N, Ci, Hi, Wi)
    const int num_n, const int num_ci, const int num_hi, const int num_wi,
    const int num_co, const int kernel_k, const int num_ho, const int num_wo,
    const int stride, const int padding)
{
    int oc = blockIdx.x;
    int k_idx = blockIdx.y;
    int CiKK = num_ci * kernel_k * kernel_k;
    if (oc >= num_co || k_idx >= CiKK) return;

    int ci = k_idx / (kernel_k * kernel_k);
    int rem = k_idx % (kernel_k * kernel_k);
    int kh = rem / kernel_k;
    int kw = rem % kernel_k;

    int tid = threadIdx.x;
    float w_val = W[oc * CiKK + k_idx];
    float sum_w = 0.0f;

    int total_nho_wo = num_n * num_ho * num_wo;

    for (int idx = tid; idx < total_nho_wo; idx += blockDim.x) {
        int n = idx / (num_ho * num_wo);
        int hw = idx % (num_ho * num_wo);
        int ho = hw / num_wo;
        int wo = hw % num_wo;

        int hi = ho * stride + kh - padding;
        int wi = wo * stride + kw - padding;

        if (hi >= 0 && hi < num_hi && wi >= 0 && wi < num_wi) {
            float gy = G[oc * total_nho_wo + idx];
            if (gy != 0.0f) {
                int x_idx = ((n * num_ci + ci) * num_hi + hi) * num_wi + wi;
                float x_val = X[x_idx];
                float diff = w_val - x_val;

                // grad_W += (x-w) * gy
                sum_w += (x_val - w_val) * gy;

                // grad_X += HardTanh(w-x) * gy (only for valid pixels)
                atomicAdd(&grad_X[x_idx], hard_tanh(diff) * gy);
            }
        } else {
            // Padded region: X=0 (same as unfold with zero-padding)
            // grad_W += (0 - w) * gy = -w * gy
            // grad_X: no valid pixel to write to
            float gy = G[oc * total_nho_wo + idx];
            if (gy != 0.0f) {
                sum_w += -w_val * gy;
            }
        }
    }

    // Block-level reduction for grad_W
    __shared__ float s_reduce[256];
    s_reduce[tid] = sum_w;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        grad_W[oc * CiKK + k_idx] = s_reduce[0];
    }
}

// --- Interface functions ---

void ADDER_CONV_FUSED_GPU(torch::Tensor x, torch::Tensor w, torch::Tensor y, int stride, int padding, int type) {
    int N = x.size(0), Ci = x.size(1), Hi = x.size(2), Wi = x.size(3);
    int Co = w.size(0), K = w.size(2);
    int Ho = (Hi + 2*padding - K) / stride + 1, Wo = (Wi + 2*padding - K) / stride + 1;
    dim3 block(16, 16), grid(CEIL_DIV(Co, BM), CEIL_DIV(N * Ho * Wo, BN));
    CONV_Fused_Final_Kernel<1><<<grid, block>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(), N, Ci, Hi, Wi, Co, K, Ho, Wo, stride, padding);
}

void ADDER_BACKWARD_FUSED_GPU(torch::Tensor grad_y, torch::Tensor x, torch::Tensor w, torch::Tensor grad_w, torch::Tensor grad_i, int stride, int padding, int type) {
    int N = x.size(0), Ci = x.size(1), Hi = x.size(2), Wi = x.size(3);
    int Co = w.size(0), K = w.size(2);
    int Ho = (Hi + 2*padding - K) / stride + 1, Wo = (Wi + 2*padding - K) / stride + 1;
    int CiKK = Ci * K * K;

    dim3 block(256);
    dim3 grid(Co, CiKK);

    CONV_Backward_Combined_Kernel<<<grid, block>>>(
        grad_y.data_ptr<float>(),
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        grad_w.data_ptr<float>(),
        grad_i.data_ptr<float>(),
        N, Ci, Hi, Wi, Co, K, Ho, Wo, stride, padding
    );
}