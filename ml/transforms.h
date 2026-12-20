// One-pass validation and projection. Keep the existing four-lane reduction
// order. A centered value rounds to f32 before multiplication, as in scores.
static inline float horizontal(v128_t s) {
    return (wasm_f32x4_extract_lane(s,0)+wasm_f32x4_extract_lane(s,1))+
           (wasm_f32x4_extract_lane(s,2)+wasm_f32x4_extract_lane(s,3));
}

static inline int project_rows(const float *x,const float *w,const double *mean,
        float *out,unsigned n,unsigned d,unsigned k,float limit) {
    v128_t bad=wasm_i32x4_splat(0);
    for(unsigned i=0;i<n;i++,x+=d) {
        for(unsigned b=0;b<k;b++) {
            v128_t sum=wasm_f32x4_splat(0);
            unsigned j=0;
            for(;j+4<=d;j+=4) {
                v128_t v=wasm_v128_load(x+j);
                if(!b) bad=wasm_v128_or(bad,wasm_v128_not(wasm_f32x4_le(wasm_f32x4_abs(v),wasm_f32x4_splat(limit))));
                if(mean) {
                    v128_t lo=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(v),wasm_v128_load(mean+j));
                    v128_t hi=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v,v,2,3,0,1)),wasm_v128_load(mean+j+2));
                    v=wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(lo),wasm_f32x4_demote_f64x2_zero(hi),0,1,4,5);
                }
                sum=wasm_f32x4_add(sum,wasm_f32x4_mul(v,wasm_v128_load(w+b*d+j)));
            }
            float s=horizontal(sum);
            for(;j<d;j++) {
                if(!(__builtin_fabsf(x[j])<=limit)) return 0;
                float v=mean?(float)(x[j]-mean[j]):x[j];
                s+=v*w[b*d+j];
            }
            *out++=s;
        }
    }
    return !wasm_v128_any_true(bad);
}

// Share validation and centering across the first two components.
static inline int paired_projection(const float*x,const float*w,const double*mean,
                                    float*out,unsigned n,unsigned d,float limit) {
    v128_t bad=wasm_i32x4_splat(0);
    for(unsigned i=0;i<n;i++,x+=d) {
        v128_t a=wasm_f32x4_splat(0),b=a;
        for(unsigned j=0;j<d;j+=4) {
            v128_t v=wasm_v128_load(x+j);
            bad=wasm_v128_or(bad,wasm_v128_not(wasm_f32x4_le(wasm_f32x4_abs(v),wasm_f32x4_splat(limit))));
            v128_t lo=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(v),wasm_v128_load(mean+j));
            v128_t hi=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v,v,2,3,0,1)),wasm_v128_load(mean+j+2));
            v=wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(lo),wasm_f32x4_demote_f64x2_zero(hi),0,1,4,5);
            a=wasm_f32x4_add(a,wasm_f32x4_mul(v,wasm_v128_load(w+j)));
            b=wasm_f32x4_add(b,wasm_f32x4_mul(v,wasm_v128_load(w+d+j)));
        }
        *out++=horizontal(a);
        *out++=horizontal(b);
    }
    return !wasm_v128_any_true(bad);
}

int projection(const float *x,const float *w,const double *mean,float *out,
               unsigned n,unsigned d,unsigned k,float limit) {
    if (!mean && k==1) {
        if (d==16) return project_rows(x,w,NULL,out,n,16,1,limit);
        return project_rows(x,w,NULL,out,n,d,1,limit);
    }
    if(mean && k==2 && d%4==0) {
        if(d==8) return paired_projection(x,w,mean,out,n,8,limit);
        if(d==16) return paired_projection(x,w,mean,out,n,16,limit);
        return paired_projection(x,w,mean,out,n,d,limit);
    }
    return project_rows(x,w,mean,out,n,d,k,limit);
}

static inline __attribute__((always_inline)) int scale_rows(const float *restrict x,const double *mean,const double *scale,float *restrict out,
                unsigned n,unsigned d,float limit) {
    v128_t bad=wasm_i32x4_splat(0);
#ifdef __wasm__
    // Fitted scales are positive doubles. Amortize the division per column.
    v128_t inv[8];
    if(d==16) for(unsigned j=0;j<16;j+=2)
        inv[j/2]=wasm_f64x2_div(wasm_f64x2_splat(1),wasm_v128_load(scale+j));
#endif
    for(unsigned i=0;i<n;i++,x+=d,out+=d) {
        unsigned j=0;
        for(;j+4<=d;j+=4) {
            v128_t v=wasm_v128_load(x+j);
            bad=wasm_v128_or(bad,wasm_v128_not(wasm_f32x4_le(wasm_f32x4_abs(v),wasm_f32x4_splat(limit))));
            v128_t lo=wasm_f64x2_promote_low_f32x4(v);
            v128_t hi=wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v,v,2,3,0,1));
            lo=wasm_f64x2_sub(lo,wasm_v128_load(mean+j));
            hi=wasm_f64x2_sub(hi,wasm_v128_load(mean+j+2));
#ifdef __wasm__
            if(d==16) {
                lo=wasm_f64x2_mul(lo,inv[j/2]);
                hi=wasm_f64x2_mul(hi,inv[j/2+1]);
            } else
#endif
            {
                lo=wasm_f64x2_div(lo,wasm_v128_load(scale+j));
                hi=wasm_f64x2_div(hi,wasm_v128_load(scale+j+2));
            }
            wasm_v128_store(out+j,wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(lo),wasm_f32x4_demote_f64x2_zero(hi),0,1,4,5));
        }
        for(;j<d;j++) {
            if(!(__builtin_fabsf(x[j])<=limit)) return 0;
            out[j]=(x[j]-mean[j])/scale[j];
        }
    }
    return !wasm_v128_any_true(bad);
}

// Specialize common widths so SIMD parameter loads can leave the row loop.
int standardize(const float *x,const double *mean,const double *scale,float *out,
                unsigned n,unsigned d,float limit) {
    if(d==8) return scale_rows(x,mean,scale,out,n,8,limit);
    if(d==16) return scale_rows(x,mean,scale,out,n,16,limit);
    return scale_rows(x,mean,scale,out,n,d,limit);
}
