// Fused reductions over the element kernels emitted by PyRust.
void scores(const float *x, const float *w, float *out, unsigned n, unsigned d, unsigned k) {
    for (unsigned i=0; i<n; i++, x+=d) {
        for (unsigned c=0; c<k; c++) {
            float tmp[4], sum[4]={0};
            unsigned j=0;
            for (; j+4<=d; j+=4) {
                product_body(4,x+j,w+c*d+j,tmp);
                for (unsigned a=0; a<4; a++) sum[a]+=tmp[a];
            }
            float s=(sum[0]+sum[1])+(sum[2]+sum[3]);
            for (; j<d; j++) s+=x[j]*w[c*d+j];
            *out++=s;
        }
    }
}

void distances(const float *x,const float *centers,float *out,unsigned n,unsigned d,unsigned k) {
    for (unsigned i=0; i<n; i++)
        for (unsigned c=0; c<k; c++)
            *out++=distance2(x+i*d,centers+c*d,d);
}

void seed(const float *x, float *c, float *mins, unsigned n,unsigned d,unsigned k) {
    unsigned next=0;
    for (unsigned b=0; b<k; b++, c+=d) {
        for (unsigned j=0; j<d; j++) c[j]=x[next*d+j];
        if (b+1==k) return;
        float far=-1;
        for (unsigned i=0; i<n; i++) {
            float s=distance2(x+i*d,c,d);
            if (!b || s<mins[i]) mins[i]=s;
            if (mins[i]>far) { far=mins[i]; next=i; }
        }
    }
}

// Reuse resident data while Lloyd's algorithm updates centers.
// Each sample contributes once, with double-precision accumulators.
void update(const float *x, float *c, const unsigned *ids, unsigned n,unsigned d,unsigned k,
            double *sum, unsigned *count) {
    for (unsigned j=0; j<k*d; j++) sum[j]=0;
    for (unsigned b=0; b<k; b++) count[b]=0;
    for (unsigned i=0; i<n; i++, x+=d) {
        unsigned b=ids[i];
        count[b]++;
        double *dst=sum+b*d;
        unsigned j=0;
        for (; j+4<=d; j+=4) {
            v128_t v=wasm_v128_load(x+j);
            wasm_v128_store(dst+j, wasm_f64x2_add(wasm_v128_load(dst+j),wasm_f64x2_promote_low_f32x4(v)));
            v=wasm_i32x4_shuffle(v,v,2,3,0,1);
            wasm_v128_store(dst+j+2,wasm_f64x2_add(wasm_v128_load(dst+j+2),wasm_f64x2_promote_low_f32x4(v)));
        }
        for (; j<d; j++) dst[j]+=x[j];
    }
    for (unsigned b=0; b<k; b++) if (count[b])
        for (unsigned j=0; j<d; j++) c[b*d+j]=sum[b*d+j]/count[b];
}

// Keep double-precision totals for subsequent iterations. Most rows stop
// moving well before Lloyd convergence, so only update the changed rows.
void revise(const float *x,float *c,const unsigned *ids,unsigned n,unsigned d,unsigned k,
            double *sum,unsigned *count,unsigned *old) {
    for(unsigned i=0;i<n;i++) {
        unsigned a=old[i],b=ids[i];
        if(a==b) continue;
        count[a]--;
        count[b]++;
        old[i]=b;
        for(unsigned j=0;j<d;j++) {
            sum[a*d+j]-=x[i*d+j];
            sum[b*d+j]+=x[i*d+j];
        }
    }
    for(unsigned b=0;b<k;b++) if(count[b])
        for(unsigned j=0;j<d;j++) c[b*d+j]=sum[b*d+j]/count[b];
}

// Avoid prefix searches on distributions where the separation certificate
// is rarely satisfied. Sampling changes the kernel choice only.
float useful_radius(const float *x,const float *c,unsigned n,unsigned d,unsigned k) {
    float radius=radius2(c,d,k);
    unsigned hits=0;
    for(unsigned i=0;i<32;i++) {
        const float *row=x+(n/32)*i*d;
        for(unsigned b=0;b<k;b++) if(distance2(row,c+b*d,d)<radius) {
            hits++;
            break;
        }
    }
    return hits>=16 ? radius : 0;
}

// Keep top-k neighbors in registers/cache rather than materializing n*m scores.
void knn(const float*x,const float*train,unsigned*out,float*best,unsigned n,unsigned m,unsigned d,unsigned k) {
    for(unsigned i=0;i<n;i++,x+=d,out+=k) {
        for(unsigned t=0;t<k;t++) best[t]=FLT_MAX;
        for(unsigned j=0;j<m;j++) {
            float s=d==16 ? distance2(x,train+j*16,16) : distance2(x,train+j*d,d);
            if(s>=best[k-1]) continue;
            unsigned h=k-1;
            while(h && s<best[h-1]) {
                best[h]=best[h-1]; out[h]=out[h-1]; h--;
            }
            best[h]=s; out[h]=j;
        }
    }
}

// Prim with linear scratch memory and no browser round trips.
void mst(const float*x,unsigned*edges,float*length,float*best,unsigned*from,unsigned n,unsigned d) {
    unsigned cur=0;
    for(unsigned j=0;j<n;j++) best[j]=FLT_MAX;
    for(unsigned i=0;i+1<n;i++) {
        best[cur]=-1;
        float min=FLT_MAX;
        unsigned next=0;
        for(unsigned j=0;j<n;j++) if(best[j]>=0) {
            float s=distance2(x+cur*d,x+j*d,d);
            if(s<best[j]) {best[j]=s;from[j]=cur;}
            if(best[j]<min) {min=best[j];next=j;}
        }
        edges[2*i]=from[next];edges[2*i+1]=next;length[i]=min;
        cur=next;
    }
}

// Centered cross products, used for PCA and tall full-rank least squares.
void gram(const float*x,const double*mean,double*out,unsigned n,unsigned d) {
    for(unsigned i=0;i<d*d;i++) out[i]=0;
    for(unsigned i=0;i<n;i++,x+=d) {
        for(unsigned j=0;j<d;j++) {
            double a=x[j]-mean[j];
            for(unsigned t=0;t<=j;t++) out[j*d+t]+=a*(x[t]-mean[t]);
        }
    }
}

// Traversal offsets and thresholds are packed by histogram.mjs.
void traverse(const float*x,const double*p,double*out,unsigned n,unsigned d,
              unsigned trees,unsigned classes,unsigned*votes) {
    for(unsigned i=0;i<n;i++,x+=d) {
        double sum=0;
        for(unsigned j=0;j<classes;j++) votes[j]=0;
        for(unsigned t=0;t<trees;t++) {
            unsigned h=(unsigned)p[t];
            while(p[h]>=0) {
                unsigned j=(unsigned)p[h];
                h=(unsigned)p[h+2+(x[j]>p[h+1])];
            }
            if(classes) votes[(unsigned)p[h+1]]++;
            else sum+=p[h+1];
        }
        if(classes) {
            unsigned best=0;
            for(unsigned j=1;j<classes;j++) if(votes[j]>votes[best]) best=j;
            out[i]=best;
        } else out[i]=sum;
    }
}

// Radius graph as a bitmap. Reuse each symmetric distance.
void radius_graph(const float*x,unsigned*bits,unsigned n,unsigned d,float eps2) {
    unsigned stride=(n+31)/32;
    for(unsigned i=0;i<n*stride;i++) bits[i]=0;
    for(unsigned i=0;i<n;i++) for(unsigned j=i;j<n;j++) {
        if(distance2(x+i*d,x+j*d,d)<=eps2) {
            bits[i*stride+j/32]|=1u<<(j%32);
            bits[j*stride+i/32]|=1u<<(i%32);
        }
    }
}

// Reduce exp(-2*abs(z)) to a small interval around zero. The degree-7
// Taylor remainder on [-ln(2)/2,ln(2)/2] is below 8e-9.
static inline double probability(double z) {
    if (z>20) return 1;
    if (z< -20) return 0;
    if (!(z==z)) return z;
    double a=2*__builtin_fabs(z);
    unsigned scale=(unsigned)(a*1.4426950408889634+0.5);
    double u=scale*0.6931471805599453-a;
    double poly=1+u*(1+u*(0.5+u*(1./6+u*(1./24+u*(1./120+u*(1./720+u/5040))))));
    double v=poly/(double)((uint64_t)1<<scale);
    return (z<0?v:1)/(1+v);
}

static inline __attribute__((always_inline)) void gradient_rows(const float*x,const unsigned*y,const float*w,float*g,unsigned n,unsigned d,unsigned hinge) {
    for(unsigned j=0;j<=d;j++) g[j]=0;
    for(unsigned i=0;i<n;i++,x+=d) {
        unsigned j=0;
        v128_t sum=wasm_f32x4_splat(0);
        for(;j+4<=d;j+=4)
            sum=wasm_f32x4_add(sum,wasm_f32x4_mul(wasm_v128_load(x+j),wasm_v128_load(w+j)));
        float z=(wasm_f32x4_extract_lane(sum,0)+wasm_f32x4_extract_lane(sum,1))+
                (wasm_f32x4_extract_lane(sum,2)+wasm_f32x4_extract_lane(sum,3))+w[d];
        for(;j<d;j++) z+=x[j]*w[j];
        float sign=y[i]?1:-1;
        float err=hinge?(sign*z<1?-sign:0):(float)(probability(z)-y[i]);
        if(!err) continue;
        v128_t e=wasm_f32x4_splat(err);
        for(j=0;j+4<=d;j+=4)
            wasm_v128_store(g+j,wasm_f32x4_add(wasm_v128_load(g+j),wasm_f32x4_mul(e,wasm_v128_load(x+j))));
        for(;j<d;j++) g[j]+=err*x[j];
        g[d]+=err;
    }
}

void gradient(const float*x,const unsigned*y,const float*w,float*g,unsigned n,unsigned d,unsigned hinge) {
    if(d==16) gradient_rows(x,y,w,g,n,16,hinge);
    else if(d==8) gradient_rows(x,y,w,g,n,8,hinge);
    else gradient_rows(x,y,w,g,n,d,hinge);
}

// Parallel variant owns complete rows, avoiding shared read-modify-write.
void radius_rows(const float*x,const float*all,unsigned*bits,unsigned n,unsigned m,unsigned d,float eps2) {
    unsigned words=(m+31)/32;
    for(unsigned i=0;i<n;i++,x+=d)
        for(unsigned w=0;w<words;w++) {
            unsigned mask=0;
            for(unsigned j=w*32;j<m && j<w*32+32;j++)
                if(distance2(x,all+j*d,d)<=eps2) mask|=1u<<(j%32);
            *bits++=mask;
        }
}

#include "transforms.h"

// Each shard computes its own double precision mean and centered scatter.
// Keep a 4x4 tile of the lower triangle live in SIMD registers.
static inline void scatter4(const float *x,const double *mean,double *out,unsigned n,unsigned d) {
    for(unsigned a=0;a<d;a+=4) for(unsigned b=0;b<=a;b+=4) {
        v128_t s[4][2]={0};
        for(unsigned i=0;i<n;i++) {
            const float *row=x+i*d;
            v128_t v=wasm_v128_load(row+b);
            v128_t lo=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(v),wasm_v128_load(mean+b));
            v128_t hi=wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v,v,2,3,0,1)),wasm_v128_load(mean+b+2));
            #pragma clang loop unroll(full)
            for(unsigned j=0;j<4;j++) {
                v128_t t=wasm_f64x2_splat(row[a+j]-mean[a+j]);
                s[j][0]=wasm_f64x2_add(s[j][0],wasm_f64x2_mul(t,lo));
                s[j][1]=wasm_f64x2_add(s[j][1],wasm_f64x2_mul(t,hi));
            }
        }
        for(unsigned j=0;j<4;j++){
            wasm_v128_store(out+(a+j)*d+b,s[j][0]);
            wasm_v128_store(out+(a+j)*d+b+2,s[j][1]);
        }
    }
}

// SIMD feature sums for WebGPU preprocessing. Accumulate in binary64.
int column_means(const float*x,double*mean,unsigned n,unsigned d,float limit) {
    if(!valid(x,n*d,limit)) return 0;
    for(unsigned j=0;j<d;j++) mean[j]=0;
    for(unsigned i=0;i<n;i++,x+=d) {
        unsigned j=0;
        for(;j+4<=d;j+=4) {
            v128_t v=wasm_v128_load(x+j);
            v128_t lo=wasm_f64x2_promote_low_f32x4(v);
            v128_t hi=wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v,v,2,3,0,1));
            wasm_v128_store(mean+j,wasm_f64x2_add(wasm_v128_load(mean+j),lo));
            wasm_v128_store(mean+j+2,wasm_f64x2_add(wasm_v128_load(mean+j+2),hi));
        }
        for(;j<d;j++) mean[j]+=x[j];
    }
    for(unsigned j=0;j<d;j++) mean[j]/=n;
    return 1;
}

int moments(const float *x,double *mean,unsigned n,unsigned d,float limit) {
    if(!column_means(x,mean,n,d,limit)) return 0;
    if(d%4==0) scatter4(x,mean,mean+d,n,d);
    else gram(x,mean,mean+d,n,d);
    return 1;
}


#ifdef __wasm__
int ols(const float*x,const double*y,double*out,unsigned n,unsigned d,float limit) {
    if(!moments(x,out,n,d,limit)) return 0;
    double *b=out+d+d*d,base=0;
    for(unsigned i=0;i<n;i++) base+=y[i];
    b[d]=base/=n;
    for(unsigned j=0;j<d;j++) b[j]=0;
    for(unsigned i=0;i<n;i++,x+=d)
        for(unsigned j=0;j<d;j++) b[j]+=(y[i]-base)*(x[j]-out[j]);
    return 1;
}

void bayes(const float*x,const float*p,unsigned*out,unsigned n,unsigned d,unsigned k) {
    for(unsigned i=0;i<n;i++,x+=d) {
        double best=-__builtin_inf();
        out[i]=0;
        for(unsigned c=0;c<k;c++) {
            double s=p[c];
            for(unsigned j=0;j<d;j++) {
                unsigned h=k+c*d+j;
                double a=(double)x[j]-p[h];
                s-=a*a*p[h+k*d];
            }
            if(s>best) {best=s;out[i]=c;}
        }
    }
}

typedef float lanes __attribute__((vector_size(16)));
typedef double pair64 __attribute__((vector_size(16)));

// Evaluate the same range-reduced sigmoid as probability in two lanes.
static inline pair64 sigmoid2(pair64 z) {
    pair64 a=(pair64)wasm_f64x2_pmin(wasm_f64x2_abs((v128_t)(z*2.0)),wasm_f64x2_splat(40));
    pair64 scale=(pair64)wasm_f64x2_floor((v128_t)(a*1.4426950408889634+0.5));
    pair64 u=scale*0.6931471805599453-a;
    pair64 poly=1.0+u*(1.0+u*(0.5+u*(1./6+u*(1./24+u*(1./120+u*(1./720+u/5040.0))))));
    // For integral scale below 64 the low six bits encode the exponent shift.
    v128_t shift=wasm_i64x2_shl((v128_t)(scale+0x1p52),52);
    pair64 v=(pair64)wasm_i64x2_sub((v128_t)poly,shift);
    v128_t one=wasm_f64x2_splat(1);
    pair64 p=(pair64)wasm_v128_bitselect((v128_t)v,one,(v128_t)(z<0))/(1.0+v);
    return (pair64)wasm_v128_bitselect(one,wasm_v128_andnot((v128_t)p,(v128_t)(z< -20)),(v128_t)(z>20));
}

// Pack once per fit. Each SIMD lane processes one independent example.
static inline void gradient8(const lanes *block,const float*w,float*g,unsigned n,unsigned hinge) {
    lanes sums[9]={0};
    for(unsigned i=0;i<n;i+=4,block+=9) {
        lanes z=w[8]+((block[0]*w[0]+block[4]*w[4])+(block[1]*w[1]+block[5]*w[5]))+
                     ((block[2]*w[2]+block[6]*w[6])+(block[3]*w[3]+block[7]*w[7]));
        lanes y=block[8],err;
        if(hinge) {
            lanes sign=y*2.f-1.f;
            err=(lanes)wasm_v128_and((v128_t)(sign*z<1.f),(v128_t)(-sign));
        } else {
            pair64 lo=sigmoid2((pair64){z[0],z[1]})-(pair64){y[0],y[1]};
            pair64 hi=sigmoid2((pair64){z[2],z[3]})-(pair64){y[2],y[3]};
            err=(lanes){lo[0],lo[1],hi[0],hi[1]};
        }
        for(unsigned j=0;j<8;j++) sums[j]+=err*block[j];
        sums[8]+=err;
    }
    for(unsigned j=0;j<9;j++) {
        lanes a=sums[j];
        g[j]=(a[0]+a[1])+(a[2]+a[3]);
    }
}

void binary_fit(const float*x,const unsigned*y,float*w,unsigned n,unsigned d,
                unsigned hinge,unsigned iterations,double lr,double l2,lanes*blocks) {
    float *g=w+d+1;
    for(unsigned j=0;j<=d;j++) w[j]=0;
    if(blocks) for(unsigned i=0;i<n;i+=4) {
        lanes *b=blocks+i/4*9;
        for(unsigned j=0;j<8;j++)
            b[j]=(lanes){x[i*8+j],x[i*8+8+j],x[i*8+16+j],x[i*8+24+j]};
        b[8]=(lanes){y[i],y[i+1],y[i+2],y[i+3]};
    }
    for(unsigned t=0;t<iterations;t++) {
        if(blocks) gradient8(blocks,w,g,n,hinge);
        else gradient(x,y,w,g,n,d,hinge);
        double rate=lr/(hinge?__builtin_sqrt(t+1):1);
        for(unsigned j=0;j<=d;j++)
            w[j]-=rate*((double)g[j]/n+(j<d?l2*w[j]:0));
    }
}
#endif

// Two passes in sample order. Retain double precision for the reduction.
int scale_stats(const float *restrict x,double *restrict out,unsigned n,unsigned d,float limit) {
    if(!column_means(x,out,n,d,limit)) return 0;
    double *v=out+d;
    for(unsigned j=0;j<d;j++) v[j]=0;
    for(unsigned i=0;i<n;i++,x+=d) {
        for(unsigned j=0;j<d;j++) {
            double a=x[j]-out[j];
            v[j]+=a*a;
        }
    }
    for(unsigned j=0;j<d;j++) v[j]=v[j]>0?__builtin_sqrt(v[j]/n):1;
    return 1;
}
