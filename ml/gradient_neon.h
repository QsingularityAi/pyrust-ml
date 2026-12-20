// Two independent sigmoid evaluations with the scalar polynomial and
// rounding order. Adjusting the exponent by -scale is exact for this range.
static inline float32x2_t errors2(float32x2_t logits,const unsigned *labels) {
    const float64x2_t z=vcvt_f64_f32(logits),one=vdupq_n_f64(1);
    float64x2_t a=vminq_f64(vabsq_f64(z)*2.0,vdupq_n_f64(40));
    uint64x2_t scale=vcvtq_u64_f64(a*1.4426950408889634+0.5);
    float64x2_t u=vcvtq_f64_u64(scale)*0.6931471805599453-a;
    float64x2_t poly=1.0+u*(1.0+u*(0.5+u*(1./6+u*(1./24+u*(1./120+u*(1./720+u/5040.0))))));
    const uint64x2_t bits=vsubq_u64(vreinterpretq_u64_f64(poly),vshlq_n_u64(scale,52));
    float64x2_t v=vreinterpretq_f64_u64(bits);
    float64x2_t p=vbslq_f64(vcltzq_f64(z),v,one)/(one+v);
    p=vbslq_f64(vcgtq_f64(z,vdupq_n_f64(20)),one,p);
    p=vbslq_f64(vcltq_f64(z,vdupq_n_f64(-20)),vdupq_n_f64(0),p);
    return vcvt_f32_f64(p-vcvtq_f64_u64(vmovl_u32(vld1_u32(labels))));
}

// Four independent dot products. Keep the original feature reduction and
// accumulate gradient contributions in increasing sample order.
static inline __attribute__((always_inline)) void logistic_tile(
    const float *x,const unsigned *y,const float *w,float *restrict g,unsigned n,unsigned d) {
    float32x4_t accum[4]={0};
    float bias=0;
    for(unsigned i=0;i<n;i+=4) {
        float err[4];
        unsigned rows=n-i<4?n-i:4;
        if(rows==4) {
            float32x4_t sums[4]={0};
            for(unsigned j=0;j<d;j+=4) {
                float32x4_t weight=vld1q_f32(w+j);
                for(unsigned r=0;r<4;r++) sums[r]+=vld1q_f32(x+(i+r)*d+j)*weight;
            }
            float32x4_t logits=vpaddq_f32(vpaddq_f32(sums[0],sums[1]),vpaddq_f32(sums[2],sums[3]))+w[d];
            vst1_f32(err,errors2(vget_low_f32(logits),y+i));
            vst1_f32(err+2,errors2(vget_high_f32(logits),y+i+2));
        } else for(unsigned r=0;r<rows;r++) {
            float32x4_t sum=vdupq_n_f32(0);
            for(unsigned j=0;j<d;j+=4) sum+=vld1q_f32(x+(i+r)*d+j)*vld1q_f32(w+j);
            float z=(sum[0]+sum[1])+(sum[2]+sum[3])+w[d];
            err[r]=(float)(probability(z)-y[i+r]);
        }
        for(unsigned r=0;r<rows;r++) {
            for(unsigned j=0;j<d;j+=4) accum[j/4]+=vld1q_f32(x+(i+r)*d+j)*err[r];
            bias+=err[r];
        }
    }
    for(unsigned j=0;j<d;j+=4) vst1q_f32(g+j,accum[j/4]);
    g[d]=bias;
}

static inline void native_gradient(const float *x,const unsigned *y,const float *w,float *g,
                                   unsigned n,unsigned d,unsigned hinge) {
    if(!hinge && d==16) logistic_tile(x,y,w,g,n,16);
    else if(!hinge && d==8) logistic_tile(x,y,w,g,n,8);
    else gradient(x,y,w,g,n,d,hinge);
}
