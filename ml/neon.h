#pragma once
// Native ARM64 adapter for the same SIMD kernels used by the browser.
// All loads/stores use memcpy so unaligned vector offsets are safe.
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint32x4_t v128_t;
static inline v128_t wasm_v128_load(const void *p) {
    v128_t v;
    memcpy(&v,p,sizeof v);
    return v;
}
static inline void wasm_v128_store(void *p,v128_t v) { memcpy(p,&v,sizeof v); }
#define wasm_i32x4_splat vdupq_n_u32
#define wasm_f32x4_splat(x) ((v128_t)vdupq_n_f32(x))
#define wasm_f32x4_extract_lane(x,i) vgetq_lane_f32((float32x4_t)(x),i)
#define wasm_i32x4_shuffle __builtin_shufflevector
#define wasm_v128_or vorrq_u32
#define wasm_v128_not vmvnq_u32
#define wasm_v128_any_true(x) vmaxvq_u32(x)
#define wasm_f32x4_abs(x) ((v128_t)vabsq_f32((float32x4_t)(x)))
#define wasm_f32x4_le(x,y) vcleq_f32((float32x4_t)(x),(float32x4_t)(y))
#define wasm_f32x4_mul(x,y) ((v128_t)vmulq_f32((float32x4_t)(x),(float32x4_t)(y)))
#define wasm_f32x4_add(x,y) ((v128_t)vaddq_f32((float32x4_t)(x),(float32x4_t)(y)))
#define wasm_f64x2_sub(x,y) ((v128_t)vsubq_f64((float64x2_t)(x),(float64x2_t)(y)))
#define wasm_f64x2_div(x,y) ((v128_t)vdivq_f64((float64x2_t)(x),(float64x2_t)(y)))
#define wasm_f64x2_promote_low_f32x4(x) ((v128_t)vcvt_f64_f32(vget_low_f32((float32x4_t)(x))))
#define wasm_f32x4_demote_f64x2_zero(x) ((v128_t)vcombine_f32(vcvt_f32_f64((float64x2_t)(x)),vdup_n_f32(0)))
#define wasm_f64x2_add(x,y) ((v128_t)vaddq_f64((float64x2_t)(x),(float64x2_t)(y)))
#define wasm_f64x2_mul(x,y) ((v128_t)vmulq_f64((float64x2_t)(x),(float64x2_t)(y)))
#define wasm_f64x2_splat(x) ((v128_t)vdupq_n_f64(x))
#define wasm_v128_load32_splat(p) ((v128_t)vld1q_dup_f32(p))
