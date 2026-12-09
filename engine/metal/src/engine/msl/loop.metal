// metal/src/engine/msl/loop.metal - the Looped Qwen3.8-Flash-Next adapter (alesha-pro/Looped-Qwen3.8-Flash-Next, MIT) on Metal.
// The math is the reference's (vllm_looped_qwen38/layers.py): low-rank LoRA adds on the core / coda projections, the
// HC workspace entry before an extra core pass, and the HC cross-pass mixer before every extra core step.  All FP32.
#include <metal_stdlib>
using namespace metal;

struct LpA { uint n_in, rt, x_stride, r0; };          // tmp[t * rt + r0 + r] = A[r] . x[t]
struct LpB { uint n_out, rank, rt, r0, y_stride; };    // y[t * y_stride + o] += sum_r tmp[t * rt + r0 + r] * B[o * rank + r]
struct LpN { uint n, hc, x_stride, y_stride, y_off; float eps; uint has_w, has_rms; };
struct LpE { uint hcd, n, hc, rank, drm; };   // drm: delta_rms_match (Open-Channel v4): d = De * ratio

// one threadgroup (256) per (rank row r, token t)
kernel void lp_a(device const float* A [[buffer(0)]], device const float* x [[buffer(1)]], device float* tmp [[buffer(2)]],
                 constant LpA& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint r = tg.x, t = tg.y;
    device const float* ar = A + (size_t) r * a.n_in;
    device const float* xr = x + (size_t) t * a.x_stride;
    float s = 0.0f;
    for (uint k = tid; k < a.n_in; k += 256) s = fma(ar[k], xr[k], s);
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        tmp[t * a.rt + a.r0 + r] = tot;
    }
}

// the same with half rows (the prompt chain's fp16 operands)
kernel void lp_a_h(device const float* A [[buffer(0)]], device const half* x [[buffer(1)]], device float* tmp [[buffer(2)]],
                   constant LpA& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint r = tg.x, t = tg.y;
    device const float* ar = A + (size_t) r * a.n_in;
    device const half* xr = x + (size_t) t * a.x_stride;
    float s = 0.0f;
    for (uint k = tid; k < a.n_in; k += 256) s = fma(ar[k], float(xr[k]), s);
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        tmp[t * a.rt + a.r0 + r] = tot;
    }
}

// one thread per (output o, token t)
kernel void lp_b(device const float* B [[buffer(0)]], device const float* tmp [[buffer(1)]], device float* y [[buffer(2)]],
                 constant LpB& a [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const uint o = gid.x, t = gid.y;
    if (o >= a.n_out) return;
    device const float* br = B + (size_t) o * a.rank;
    device const float* tr = tmp + t * a.rt + a.r0;
    float s = 0.0f;
    for (uint r = 0; r < a.rank; ++r) s = fma(tr[r], br[r], s);
    y[(size_t) t * a.y_stride + o] += s;
}

// grouped RMSNorm: per (stream c, token t), y = x * rsqrt(mean(x^2) + eps) * w; rms_out[t * hc + c] = sqrt(mean + eps)
kernel void lp_gn(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                  device float* rms_out [[buffer(3)]], constant LpN& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y;
    device const float* xr = x + (size_t) t * a.x_stride + c * a.n;
    float ss = 0.0f;
    for (uint d = tid; d < a.n; d += 256) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float ms = tot / float(a.n) + a.eps;
    if (a.has_rms && tid == 0) rms_out[t * a.hc + c] = sqrt(ms);
    const float rs = rsqrt(ms);
    device float* yr = y + (size_t) t * a.y_stride + a.y_off + c * a.n;
    device const float* wr = w + c * a.n;
    for (uint d = tid; d < a.n; d += 256) yr[d] = a.has_w ? xr[d] * rs * wr[d] : xr[d] * rs;
}

// the workspace entry: R = anchor + gs * (ns * rms_a - anchor) + gm * (tmp . entry_b[j]);  ns at cat[t * 2 hcd + j]
kernel void lp_entry(device const float* anchor [[buffer(0)]], device const float* cat [[buffer(1)]],
                     device const float* rms_a [[buffer(2)]], device const float* tmp [[buffer(3)]],
                     device const float* eb [[buffer(4)]], device const float* gs [[buffer(5)]], device const float* gm [[buffer(6)]],
                     device float* R [[buffer(7)]], constant LpE& a [[buffer(8)]], device const float* De [[buffer(9)]],
                     device const float* ratio [[buffer(10)]], uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= a.hcd) return;
    const float av = anchor[(size_t) t * a.hcd + j];
    const float sh = cat[(size_t) t * 2 * a.hcd + j] * rms_a[t * a.hc + j / a.n];
    float d = 0.0f;
    if (a.drm) d = De[(size_t) t * a.hcd + j] * ratio[t * a.hc + j / a.n];
    else {
        device const float* br = eb + (size_t) j * a.rank;
        device const float* tr = tmp + t * a.rank;
        for (uint r = 0; r < a.rank; ++r) d = fma(tr[r], br[r], d);
    }
    R[(size_t) t * a.hcd + j] = av + gs[j] * (sh - av) + gm[j] * d;
}

// the cross-pass mixer: R = x + dk * x + g * (tmp . mix_b[j])   (in place on R)
kernel void lp_mix(device float* R [[buffer(0)]], device const float* tmp [[buffer(1)]], device const float* mb [[buffer(2)]],
                   device const float* g [[buffer(3)]], device const float* dk [[buffer(4)]], constant LpE& a [[buffer(5)]],
                   device const float* De [[buffer(6)]], device const float* ratio [[buffer(7)]], uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= a.hcd) return;
    float d = 0.0f;
    if (a.drm) d = De[(size_t) t * a.hcd + j] * ratio[t * a.hc + j / a.n];
    else {
        device const float* br = mb + (size_t) j * a.rank;
        device const float* tr = tmp + t * a.rank;
        for (uint r = 0; r < a.rank; ++r) d = fma(tr[r], br[r], d);
    }
    const float x = R[(size_t) t * a.hcd + j];
    R[(size_t) t * a.hcd + j] = x + dk[j] * x + g[j] * d;
}

// delta_rms_match: De[t * hcd + j] = tmp[t] . B[j] (the low-rank delta, materialized so its per-stream RMS can be taken)
kernel void lp_dv(device const float* tmp [[buffer(0)]], device const float* B [[buffer(1)]], device float* De [[buffer(2)]],
                  constant LpE& a [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= a.hcd) return;
    device const float* br = B + (size_t) j * a.rank;
    device const float* tr = tmp + t * a.rank;
    float d = 0.0f;
    for (uint r = 0; r < a.rank; ++r) d = fma(tr[r], br[r], d);
    De[(size_t) t * a.hcd + j] = d;
}
// ratio[t * hc + c] = rms(ref[t] stream c) / rms(D[t] stream c), each sqrt(mean(x^2) + 1e-6) (layers.py rms_match_per_stream)
struct LpR { uint n, hc, ref_stride, d_stride; };
kernel void lp_rr(device const float* ref [[buffer(0)]], device const float* D [[buffer(1)]], device float* ratio [[buffer(2)]],
                  constant LpR& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float pr[8], pd[8];
    const uint c = tg.x, t = tg.y;
    device const float* rr = ref + (size_t) t * a.ref_stride + c * a.n;
    device const float* dr = D + (size_t) t * a.d_stride + c * a.n;
    float sr = 0.0f, sd = 0.0f;
    for (uint d = tid; d < a.n; d += 256) { sr = fma(rr[d], rr[d], sr); sd = fma(dr[d], dr[d], sd); }
    sr = simd_sum(sr); sd = simd_sum(sd);
    if (lane == 0) { pr[sg] = sr; pd[sg] = sd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tr = 0.0f, td = 0.0f;
        for (int i = 0; i < 8; ++i) { tr += pr[i]; td += pd[i]; }
        ratio[t * a.hc + c] = sqrt(tr / float(a.n) + 1e-6f) / sqrt(td / float(a.n) + 1e-6f);
    }
}

kernel void lp_copy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

// ---- the decode window (up to 8 tokens): the weight rows are read once for all the tokens
struct LpA8 { uint n_in, rt, x_stride, r0, ntok; };
// tmp[t * rt + r0 + r] = A[r] . x[t] for t < ntok; one threadgroup (256) per rank row r.  The same sums in the same order as lp_a.
kernel void lp_a8(device const float* A [[buffer(0)]], device const float* x [[buffer(1)]], device float* tmp [[buffer(2)]],
                  constant LpA8& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][8];
    const uint r = tg.x;
    device const float* ar = A + (size_t) r * a.n_in;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = tid; k < a.n_in; k += 256) {
        const float av = ar[k];
        for (uint t = 0; t < 8; ++t) if (t < a.ntok) s[t] = fma(av, x[(size_t) t * a.x_stride + k], s[t]);
    }
    for (uint t = 0; t < 8; ++t) {
        const float v = simd_sum(s[t]);
        if (lane == 0) part[t][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.ntok) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[tid][i];
        tmp[tid * a.rt + a.r0 + r] = tot;
    }
}

// the mixers of all the extra steps at once (m_prev is the same for every step):
//   lp_rs:  rs[t * hc + c] = rsqrt(mean(mprev[t][c]^2) + eps)                         (lp_gn's reduction)
//   lp_am:  tmp[(s * 8 + t) * rank + r] = A_s[r] . (mprev[t] * rs[t] * w_s)           (lp_gn then lp_a, the same products and order)
//   lp_dm:  D[(s * 8 + t) * hcd + j] = tmp[s][t] . B_s[j]                              (lp_mix's sum)
struct LpM { uint hcd, n, hc, rank, ntok; float eps; };
kernel void lp_rs(device const float* x [[buffer(0)]], device float* rs [[buffer(1)]], constant LpM& a [[buffer(2)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y;
    device const float* xr = x + (size_t) t * a.hcd + c * a.n;
    float ss = 0.0f;
    for (uint d = tid; d < a.n; d += 256) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        rs[t * a.hc + c] = rsqrt(tot / float(a.n) + a.eps);
    }
}
// one threadgroup (256) per (rank row r, step s)
kernel void lp_am(device const float* A [[buffer(0)]], device const float* w [[buffer(1)]], device const float* x [[buffer(2)]],
                  device const float* rs [[buffer(3)]], device float* tmp [[buffer(4)]], constant LpM& a [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][8];
    const uint r = tg.x, st = tg.y;
    device const float* ar = A + ((size_t) st * a.rank + r) * a.hcd;
    device const float* wr = w + (size_t) st * a.hcd;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = tid; k < a.hcd; k += 256) {
        const float av = ar[k], wv = wr[k];
        const uint c = k / a.n;
        for (uint t = 0; t < 8; ++t)
            if (t < a.ntok) s[t] = fma(av, x[(size_t) t * a.hcd + k] * rs[t * a.hc + c] * wv, s[t]);
    }
    for (uint t = 0; t < 8; ++t) {
        const float v = simd_sum(s[t]);
        if (lane == 0) part[t][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.ntok) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[tid][i];
        tmp[((size_t) st * 8 + tid) * a.rank + r] = tot;
    }
}
// one thread per (j, step s), all the tokens
kernel void lp_dm(device const float* tmp [[buffer(0)]], device const float* B [[buffer(1)]], device float* D [[buffer(2)]],
                  constant LpM& a [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, st = gid.y;
    if (j >= a.hcd) return;
    device const float* br = B + ((size_t) st * a.hcd + j) * a.rank;
    float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint r = 0; r < a.rank; ++r) {
        const float bv = br[r];
        for (uint t = 0; t < 8; ++t) if (t < a.ntok) d[t] = fma(tmp[((size_t) st * 8 + t) * a.rank + r], bv, d[t]);
    }
    for (uint t = 0; t < a.ntok; ++t) D[((size_t) st * 8 + t) * a.hcd + j] = d[t];
}

// the pending HC write applied (gr_norm's R' = fma(bo, 2 sigmoid(inj / hc), R), when apply), then optionally
// copied to dst (the anchor / m_prev) and/or the mixer of step s with its precomputed D (lp_mix's x + dk x + g d)
struct LpAp { uint hcd, n, hc, ntok, apply, copy, mix, step, drm; };
kernel void lp_apply(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]], device const float* inj [[buffer(2)]],
                     device float* dst [[buffer(3)]], device const float* D [[buffer(4)]], device const float* g [[buffer(5)]],
                     device const float* dk [[buffer(6)]], constant LpAp& a [[buffer(7)]], device const float* ratio [[buffer(8)]],
                     uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= a.hcd) return;
    const size_t i = (size_t) t * a.hcd + j;
    float v = R[i];
    if (a.apply) {
        const uint c = j / a.n, d = j % a.n;
        const float gg = 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc)));
        v = fma(bo[(size_t) t * a.n + d], gg, v);
    }
    if (a.copy) dst[i] = v;
    if (a.mix) {
        float dv = D[((size_t) a.step * 8 + t) * a.hcd + j];
        if (a.drm) dv *= ratio[t * a.hc + j / a.n];   // the ratio was taken from R after the apply (a separate dispatch)
        v = v + dk[(size_t) a.step * a.hcd + j] * v + g[(size_t) a.step * a.hcd + j] * dv;
    }
    R[i] = v;
}
