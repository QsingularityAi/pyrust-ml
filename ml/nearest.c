// Included after the checked Pyrust translation unit. The JS adapter owns
// disjoint regions of linear memory and validates all dimensions.
static inline float distance2(const float *x, const float *c, unsigned d) {
    float sums[4] = {0}, tmp[4];
    unsigned j = 0;
    for (; j + 4 <= d; j += 4) {
        kernel_body(4, x+j, c+j, tmp);
        for (unsigned lane = 0; lane < 4; ++lane) sums[lane] += tmp[lane];
    }
    float total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (; j < d; ++j) {
        kernel_body(1, x+j, c+j, tmp);
        total += tmp[0];
    }
    return total;
}

void nearest(const float *x, const float *centers, unsigned *out,
             unsigned n, unsigned d, unsigned k) {
    for (unsigned i = 0; i < n; ++i, x += d) {
        float best = distance2(x, centers, d);
        float second = FLT_MAX;
        unsigned index = 0;
        for (unsigned b = 1; b < k; ++b) {
            float score = distance2(x, centers+b*d, d);
            if (score < best) {
                second = best;
                best = score;
                index = b;
            } else if (score < second) second = score;
        }
        out[i] = second <= best*1.00001f ? UINT32_MAX-1 : index;
    }
}

#ifdef __wasm__
#include <wasm_simd128.h>
#else
#include "neon.h"
#endif

// Check four elements at a time in the same worker that consumes the block.
int valid(const float *x, unsigned count, float limit) {
    v128_t bad = wasm_i32x4_splat(0);
    unsigned i = 0;
    for (; i+4 <= count; i+=4) {
        v128_t a = wasm_f32x4_abs(wasm_v128_load(x+i));
        bad = wasm_v128_or(bad, wasm_v128_not(wasm_f32x4_le(a, wasm_f32x4_splat(limit))));
    }
    for (; i<count; i++) if (!(__builtin_fabsf(x[i]) <= limit)) return 0;
    return !wasm_v128_any_true(bad);
}

// Transpose each panel of 16 centers once, then reuse it across all rows.
void pack(const float *c, float *packed, unsigned d, unsigned k) {
    for (unsigned b=0; b<k; b+=16)
        for (unsigned j=0; j<d; j++)
            for (unsigned t=0; t<16; t++)
                *packed++ = b+t < k ? c[(b+t)*d+j] : 0;
}

// Each SIMD lane tracks a separate center. Four rows share each panel load.
void tiled(const float *x, const float *panels, unsigned *out,
           unsigned n, unsigned d, unsigned k) {
    for (unsigned i=0; i<n; i+=4, x+=4*d) {
        float best[4] = {FLT_MAX,FLT_MAX,FLT_MAX,FLT_MAX};
        float second[4] = {FLT_MAX,FLT_MAX,FLT_MAX,FLT_MAX};
        unsigned ids[4] = {0};
        for (unsigned b=0; b<k; b+=16) {
            v128_t sums[4][4] = {0};
            for (unsigned j=0; j<d; j++) {
                const float *panel = panels+b*d+j*16;
                #pragma clang loop unroll(full)
                for (unsigned r=0; r<4; r++) {
                    float broadcast[4], tmp[4];
                    wasm_v128_store(broadcast, wasm_v128_load32_splat(x+r*d+j));
                    #pragma clang loop unroll(full)
                    for (unsigned t=0; t<4; t++) {
                        kernel_body(4, broadcast, panel+t*4, tmp);
                        sums[r][t] = wasm_f32x4_add(sums[r][t], wasm_v128_load(tmp));
                    }
                }
            }
            for (unsigned r=0; r<4; r++) {
                float scores[16];
                for (unsigned t=0; t<4; t++) wasm_v128_store(scores+4*t, sums[r][t]);
                for (unsigned t=0; t<16 && b+t<k; t++) {
                    if (scores[t] < best[r]) {
                        second[r] = best[r];
                        best[r] = scores[t];
                        ids[r] = b+t;
                    } else if (scores[t] < second[r]) second[r] = scores[t];
                }
            }
        }
        for (unsigned r=0; r<4 && i+r<n; r++)
            out[i+r] = second[r] <= best[r]*1.00001f ? UINT32_MAX-1 : ids[r];
    }
}

// Triangle inequality: if a row is within half the minimum separation
// of a candidate, no other center can be closer. Leave rounding headroom.
float radius2(const float *c,unsigned d,unsigned k) {
    float r=FLT_MAX;
    for (unsigned i=0;i<k;i++) for(unsigned j=0;j<i;j++) {
        float a=distance2(c+i*d,c+j*d,d);
        if (a<r) r=a;
    }
    return r*0.249f;
}

void bounded(const float *x,const float *c,unsigned *out,unsigned n,unsigned d,unsigned k,float radius) {
    for(unsigned i=0;i<n;i++,x+=d) {
        unsigned candidate=0;
        float best=FLT_MAX;
        for(unsigned b=0;b<k;b++) {
            float a=distance2(x,c+b*d,12);
            if(a<best) {candidate=b;best=a;}
        }
        if(distance2(x,c+candidate*d,d)<radius) out[i]=candidate;
        else nearest(x,c,out+i,1,d,k);
    }
}
