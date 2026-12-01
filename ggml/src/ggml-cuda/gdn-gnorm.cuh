#pragma once

#include "common.cuh"

// GDN gated norm, y = x*rsqrt(mean(x^2) + eps)*w*sigmoid(z) per 128-value head row (+ its q8_1 copy for the output
// projection), shared by hc_gdn_gated_norm (hc-persist.cu) and the delta-net kernels' epilogue (gated_delta_net.cu).
// The operations are spelled out with contraction off so that both kernels round identically, and identically to
// what hip-clang made of the original `warp_reduce_sum(v*v)` / `ss/128.0f + eps` code: the first butterfly step fused
// the lane's own square into an fma with the partner's rounded square, and the mean became fma(ss, 1/128, eps).

// sum of v^2 over the 32-lane group
static __device__ __forceinline__ float gdn_gn_sumsq32(const float v) {
#pragma clang fp contract(off)
    const float p = v*v;
    float x = __builtin_fmaf(v, v, __shfl_xor(p, 16, 32));
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

// the normalized, weighted and gated value from the four 32-lane partial sums of the row
static __device__ __forceinline__ float gdn_gn_value(const float v, const float r0, const float r1, const float r2,
        const float r3, const float eps, const float w, const float zz) {
#pragma clang fp contract(off)
    float ss = 0.0f;
    ss += r0;
    ss += r1;
    ss += r2;
    ss += r3;
    const float r = rsqrtf(__builtin_fmaf(ss, 0.0078125f, eps));
    return (v*r)*w*(1.0f/(1.0f + expf(-zz)));
}

// store o and (yq) its q8_1 copy; idx = element index of o in the [128, H, T] output; all 32 lanes of the group call it
static __device__ __forceinline__ void gdn_gn_store(const float o, float * __restrict__ y, block_q8_1 * __restrict__ yq,
        const int64_t idx, const int k) {
    y[idx] = o;
    if (yq) {
        const float amax = warp_reduce_max<QK8_1>(fabsf(o));
        const float sum  = warp_reduce_sum<QK8_1>(o);
        const float d = amax/127.0f;
        block_q8_1 & b = yq[idx/QK8_1];
        b.qs[k % QK8_1] = amax == 0.0f ? 0 : (int8_t) roundf(o/d);
        if (k % QK8_1 == 0) {
            b.ds = make_half2(d, sum);
        }
    }
}

// epilogue parameters for the delta-net kernels (y == nullptr: off). x, y, z are [128, H, T] (one sequence); cnt has
// one zeroed counter per head, left zeroed again by the head's last block
struct gdn_gn_params {
    const float * w;
    const float * z;
    float       * y;
    block_q8_1  * yq;
    unsigned int * cnt;
    float         eps;
};

// called by every thread of every block at the very end of the delta-net kernel, after its attention outputs are
// stored: the last of the gridDim.z blocks of head h normalizes the head's n_tok rows (128 threads per token, NT >=
// 128*n_tok). The count is a release/acquire hand-off without waiting, so no block ever spins.
template <int NT>
static __device__ __forceinline__ void gdn_gn_epilogue(const gdn_gn_params & gn, const float * __restrict__ x,
        const int H, const int h, const int n_tok) {
    static_assert(NT % 128 == 0, "the epilogue maps 128 threads to a token row");
    __shared__ unsigned int s_last;
    __shared__ float        s_red[NT/128][4];
    __threadfence();  // this thread's output stores, before the block is counted
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&gn.cnt[h], 1u);
        s_last = prev == gridDim.z - 1;
        if (s_last) {
            atomicExch(&gn.cnt[h], 0u);
        }
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();  // the other blocks' rows: drop stale L1 lines before reading them
    const int  t   = threadIdx.x / 128;
    const int  k   = threadIdx.x % 128;
    const bool act = t < n_tok;
    const int64_t idx = (int64_t) t*H*128 + (int64_t) h*128 + k;
    const float v  = act ? x[idx] : 0.0f;
    const float ss = gdn_gn_sumsq32(v);  // 32-lane groups never straddle two tokens (128-thread rows)
    if (act && k % 32 == 0) {
        s_red[t][k/32] = ss;
    }
    __syncthreads();
    if (act) {
        const float o = gdn_gn_value(v, s_red[t][0], s_red[t][1], s_red[t][2], s_red[t][3], gn.eps, gn.w[k], gn.z[idx]);
        gdn_gn_store(o, gn.y, gn.yq, idx, k);
    }
}
