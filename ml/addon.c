// Node-API boundary. Inputs are read-only for the lifetime of a synchronous
// call. Only complete rows are given to libdispatch, with private scratch.
#include <node_api.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include "model.c"
#include "gradient_neon.h"

#define REQUIRE(ok) do { if(!(ok)) { napi_throw_range_error(env,NULL,"Invalid native " #ok); return NULL; } } while(0)
#define OP(name) (!strcmp(op,#name))
#define VIEW(i,T,kind,ptr,len) \
    T *ptr; size_t len; \
    REQUIRE(view(env,args[i],napi_##kind,&len,(void**)&ptr))
#define OUTPUT(T,kind,count) \
    T *out; napi_value result; \
    REQUIRE(output(env,napi_##kind,sizeof(T),(count),&result,(void**)&out))
#define SCRATCH(T,name,count) \
    T *name __attribute__((cleanup(release)))=calloc((count),sizeof(T)); REQUIRE(name)

static void release(void *address) { free(*(void**)address); }
static int view(napi_env env,napi_value value,napi_typedarray_type type,size_t *len,void **ptr) {
    napi_typedarray_type actual;
    napi_value buffer;
    bool plain=false;
    return napi_get_typedarray_info(env,value,&actual,len,ptr,&buffer,NULL)==napi_ok &&
        actual==type && *ptr && *len && *len<=0x1fffffff &&
        napi_is_arraybuffer(env,buffer,&plain)==napi_ok && plain;
}
static int output(napi_env env,napi_typedarray_type type,size_t width,size_t n,napi_value *result,void **ptr) {
    napi_value data;
    return n && n<=0x7fffffff/width &&
        napi_create_arraybuffer(env,n*width,ptr,&data)==napi_ok &&
        napi_create_typedarray(env,type,n,data,0,result)==napi_ok;
}
static int index_ok(double x,size_t limit) {
    return x>=0 && x<limit && x==floor(x);
}
// A forward-only packed tree cannot cycle. Check the entire layout before
// passing any child offsets to the unchecked traversal kernel.
static int tree_ok(double *p,size_t len,unsigned k,unsigned d,unsigned classes) {
    if(!k || len<=k || (len-k)%4) return 0;
    for(size_t t=0;t<k;t++)
        if(!index_ok(p[t],len)||p[t]<k||((unsigned)p[t]-k)%4) return 0;
    for(size_t h=k;h<len;h+=4) {
        if(p[h]==-1) {
            if(!isfinite(p[h+1]) || (classes && !index_ok(p[h+1],classes))) return 0;
        } else {
            if(!index_ok(p[h],d)) return 0;
            for(int j=2;j<=3;j++) {
                double a=p[h+j];
                if(!index_ok(a,len)||a<=h||((unsigned)a-k)%4) return 0;
            }
        }
    }
    return 1;
}

// Score all sampled binary/regression features of a node in one pass per
// feature. Row order, gain threshold and arithmetic match histogram.mjs.
static napi_value split_node(napi_env env,napi_value *args,unsigned d) {
    VIEW(1,uint8_t,uint8_array,bins,size);
    VIEW(3,double,float64_array,y,n);
    VIEW(6,uint32_t,uint32_array,indices,len);
    REQUIRE(n*d==size && len>1 && indices[0] && indices[0]<len-1);
    unsigned m=indices[0],*features=indices+1,*ids=features+m;
    size_t count=len-1-m;
    double sum=0;
    for(size_t i=0;i<count;i++) {
        REQUIRE(ids[i]<n);
        sum+=y[ids[i]];
    }
    int split=-1;
    unsigned cut=0;
    double best=sum*sum/count;
    for(unsigned f=0;f<m;f++) {
        unsigned j=features[f];
        REQUIRE(j<d);
        unsigned counts[256]={0};
        double sums[256]={0};
        for(size_t i=0;i<count;i++) {
            unsigned row=ids[i],b=bins[row*d+j];
            counts[b]++;
            sums[b]+=y[row];
        }
        unsigned left=0;
        double s=0;
        for(unsigned h=0;h<128;h++) {
            if(!counts[h]) continue;
            left+=counts[h];
            if(left==count) break;
            s+=sums[h];
            double score=s*s/left+(sum-s)*(sum-s)/(count-left);
            if(score>best+1e-12) {best=score;split=j;cut=h;}
        }
    }
    napi_value result;
    REQUIRE(napi_create_double(env,split<0?-1:split*128.0+cut,&result)==napi_ok);
    return result;
}

// Keep Jacobi sweep order and thresholds identical to the browser solver.
// The output holds eigenvalues followed by the row-major eigenvector matrix.
static napi_value jacobi(napi_env env,napi_value *args,size_t d) {
    VIEW(1,double,float64_array,input,len);
    REQUIRE(d<=512 && len==d*d);
    OUTPUT(double,float64_array,d+len);
    SCRATCH(double,a,len);
    memcpy(a,input,8*len);
    double *v=out+d;
    memset(v,0,8*len);
    for(unsigned i=0;i<d;i++) v[i*d+i]=1;
    for(unsigned sweep=0;sweep<80;sweep++) {
        int changed=0;
        for(unsigned p=0;p<d;p++) for(unsigned q=p+1;q<d;q++) {
            double u=a[p*d+p],w=a[q*d+q],h=a[p*d+q];
            if(fabs(h)<=1e-12*(fabs(u)+fabs(w))) continue;
            changed=1;
            double angle=atan2(2*h,w-u)/2;
            double c=cos(angle),s=sin(angle);
            for(unsigned j=0;j<d;j++) {
                if(j!=p && j!=q) {
                    double l=a[j*d+p],r=a[j*d+q];
                    a[p*d+j]=a[j*d+p]=c*l-s*r;
                    a[q*d+j]=a[j*d+q]=s*l+c*r;
                }
                double l=v[j*d+p],r=v[j*d+q];
                v[j*d+p]=c*l-s*r;
                v[j*d+q]=s*l+c*r;
            }
            a[p*d+p]=c*c*u+s*s*w-2*c*s*h;
            a[q*d+q]=s*s*u+c*c*w+2*c*s*h;
            a[p*d+q]=a[q*d+p]=0;
        }
        if(!changed) {
            for(unsigned i=0;i<d;i++) out[i]=a[i*d+i];
            return result;
        }
    }
    napi_throw_error(env,NULL,"PCA eigensolver failed to converge");
    return NULL;
}

// Binary GaussianNB. Keep one class per NEON lane and four independent
// row accumulators. Each score uses the scalar feature order and doubles.
static inline __attribute__((always_inline)) size_t bayes_binary(
        const float *x,const float *p,unsigned *out,size_t n,unsigned d) {
    const float64x2_t prior=vcvt_f64_f32(vld1_f32(p));
    const float *mean=p+2,*precision=mean+2*d;
    size_t i=0;
    for(;i+4<=n;i+=4,x+=4*d) {
        float64x2_t score[4]={prior,prior,prior,prior};
        for(unsigned j=0;j<d;j++) {
            float64x2_t mu={mean[j],mean[d+j]};
            float64x2_t factor={precision[j],precision[d+j]};
            #pragma clang loop unroll(full)
            for(unsigned r=0;r<4;r++) {
                float64x2_t a=vdupq_n_f64(x[r*d+j])-mu;
                score[r]-=a*a*factor;
            }
        }
        // Equal scores retain the first class, just like the scalar path.
        for(unsigned r=0;r<4;r++) out[i+r]=score[r][1]>score[r][0];
    }
    return i;
}

static napi_value execute(napi_env env,napi_callback_info info) {
    napi_value args[7];
    size_t argc=7;
    REQUIRE(napi_get_cb_info(env,info,&argc,args,NULL,NULL)==napi_ok && argc==7);
    char op[24];
    double width,number,m;
    REQUIRE(napi_get_value_string_utf8(env,args[0],op,sizeof op,NULL)==napi_ok);
    REQUIRE(napi_get_value_double(env,args[2],&width)==napi_ok && index_ok(width,1<<29) && width);
    REQUIRE(napi_get_value_double(env,args[4],&number)==napi_ok && index_ok(number,1<<29));
    REQUIRE(napi_get_value_double(env,args[5],&m)==napi_ok && m>=0);
    if(OP(jacobi)) return jacobi(env,args,width);
    if(OP(split)) return split_node(env,args,width);
    VIEW(1,float,float32_array,x,nx);
    const unsigned d=width,k=number,n=nx/d;
    const size_t kd=(size_t)k*d;
    REQUIRE(nx%d==0);
    const float limit=sqrt(3e38/d)/2;
    if(OP(ols)) {
        VIEW(3,double,float64_array,y,ny);
        REQUIRE(ny==n);
        OUTPUT(double,float64_array,(size_t)d*d+2ul*d+1);
        REQUIRE(moments(x,out,n,d,limit));
        double *b=out+d+(size_t)d*d;
        double base=0;
        for(unsigned i=0;i<n;i++) base+=y[i];
        b[d]=base/=n;
        memset(b,0,8*d);
        for(size_t i=0;i<n;i++) {
            float64x2_t a=vdupq_n_f64(y[i]-base);
            unsigned j=0;
            for(;j+2<=d;j+=2) {
                float64x2_t z=vcvt_f64_f32(vld1_f32(x+i*d+j));
                z=vsubq_f64(z,vld1q_f64(out+j));
                vst1q_f64(b+j,vaddq_f64(vld1q_f64(b+j),vmulq_f64(z,a)));
            }
            if(j<d) b[j]+=(y[i]-base)*(x[i*d+j]-out[j]);
        }
        return result;
    }
    if(OP(moments)) {
        const size_t stride=d+(size_t)d*d;
        OUTPUT(double,float64_array,stride);
        if(n<2048 || nx*d<1000000 || stride>1048576) {
            REQUIRE(moments(x,out,n,d,limit));
            return result;
        }
        // Combine centered scatters in the same shard order as the Wasm pool.
        SCRATCH(double,local,12*stride);
        SCRATCH(int,ok,12);
        dispatch_apply(12,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=n*b/12,hi=n*(b+1)/12;
            ok[b]=moments(x+lo*d,local+b*stride,hi-lo,d,limit);
        });
        memset(out,0,stride*sizeof(double));
        for(size_t b=0;b<12;b++) {
            REQUIRE(ok[b]);
            unsigned rows=n*(b+1)/12-n*b/12;
            for(unsigned j=0;j<d;j++) out[j]+=local[b*stride+j]*rows;
        }
        for(unsigned j=0;j<d;j++) out[j]/=n;
        for(size_t b=0;b<12;b++) {
            unsigned rows=n*(b+1)/12-n*b/12;
            double *part=local+b*stride;
            for(unsigned j=0;j<d;j++) {
                double a=(part[j]-out[j])*rows;
                for(unsigned h=0;h<=j;h++) {
                    size_t pos=d+j*d+h;
                    out[pos]+=part[pos]+a*(part[h]-out[h]);
                }
            }
        }
        return result;
    }
    if(OP(scaleFit)) {
        OUTPUT(double,float64_array,2ul*d);
        REQUIRE(scale_stats(x,out,n,d,limit));
        return result;
    }
    if(OP(scale)) {
        VIEW(3,double,float64_array,mean,nm);
        VIEW(6,double,float64_array,scale,ns);
        REQUIRE(nm==d && ns==d);
        OUTPUT(float,float32_array,nx);
        if(nx>=131072 && n>=1024) {
            SCRATCH(int,ok,8);
            dispatch_apply(8,DISPATCH_APPLY_AUTO,^(size_t i){
                unsigned lo=n*i/8,hi=n*(i+1)/8;
                ok[i]=standardize(x+lo*d,mean,scale,out+lo*d,hi-lo,d,limit);
            });
            for(int i=0;i<8;i++) REQUIRE(ok[i]);
        } else REQUIRE(standardize(x,mean,scale,out,n,d,limit));
        return result;
    }
    if(OP(pca)||OP(scores)) {
        VIEW(3,float,float32_array,w,nw);
        REQUIRE(nw==kd);
        double *center=NULL;
        if(OP(pca)) {
            VIEW(6,double,float64_array,mean,nm);
            REQUIRE(nm==d);
            center=mean;
        }
        OUTPUT(float,float32_array,(size_t)n*k);
        if(center && nx>=131072 && n>=1024) {
            SCRATCH(int,ok,8);
            dispatch_apply(8,DISPATCH_APPLY_AUTO,^(size_t i){
                unsigned lo=n*i/8,hi=n*(i+1)/8;
                ok[i]=projection(x+lo*d,w,center,out+lo*k,hi-lo,d,k,limit);
            });
            for(int i=0;i<8;i++) REQUIRE(ok[i]);
        } else REQUIRE(projection(x,w,center,out,n,d,k,limit));
        return result;
    }
    if(!OP(residual)) REQUIRE(valid(x,nx,limit));
    if(OP(binary)) {
        VIEW(3,unsigned,uint32_array,y,ny);
        VIEW(6,double,float64_array,opts,no);
        REQUIRE(ny==n && no==2 && k && (m==0||m==1));
        OUTPUT(float,float32_array,d+1);
        memset(out,0,(d+1)*4);
        const unsigned parts=nx>=131072?12:1;
        const size_t stride=(d+16ul)&~15ul;
        SCRATCH(float,g,parts*stride);
        for(unsigned t=0;t<k;t++) {
            if(parts==1) native_gradient(x,y,out,g,n,d,m);
            else dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
                unsigned lo=n*b/parts,hi=n*(b+1)/parts;
                native_gradient(x+lo*d,y+lo,out,g+b*stride,hi-lo,d,m);
            });
            double rate=opts[0]/(m?sqrt(t+1):1);
            for(unsigned j=0;j<=d;j++) {
                double a=0;
                for(unsigned h=0;h<parts;h++) a+=g[h*stride+j];
                out[j]-=rate*(a/n+(j<d?opts[1]*out[j]:0));
            }
        }
        return result;
    }
    if(OP(copy)||OP(residual)) {
        OUTPUT(float,float32_array,nx);
        if(OP(copy)) memcpy(out,x,nx*4);
        else {
            VIEW(3,float,float32_array,p,np);
            REQUIRE(np==nx);
            residual_body(nx,x,p,out);
        }
        return result;
    }
    if(OP(traverse)) {
        VIEW(3,double,float64_array,p,np);
        REQUIRE(index_ok(m,1<<24) && tree_ok(p,np,k,d,m));
        OUTPUT(double,float64_array,n);
        const unsigned parts=(size_t)n*k>=8192 && m<65536?32:1;
        const size_t stride=(size_t)m+16;
        SCRATCH(unsigned,votes,parts*stride);
        if(parts==1) traverse(x,p,out,n,d,k,m,votes);
        else dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=n*b/parts,hi=n*(b+1)/parts;
            traverse(x+lo*d,p,out+lo,hi-lo,d,k,m,votes+b*stride);
        });
        return result;
    }
    if(OP(bins)) {
        VIEW(3,float,float32_array,cuts,nc);
        REQUIRE(nc==128ul*d);
        OUTPUT(uint8_t,uint8_array,nx);
        const unsigned parts=nx>=65536?32:1;
        dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
            for(size_t i=n*b/parts*d;i<n*(b+1)/parts*d;i+=d) {
                for(unsigned j=0;j<d;j++) {
                    unsigned h=0;
                    for(unsigned step=64;step;step/=2)
                        h+=x[i+j]>cuts[j*128+h+step-1]?step:0;
                    out[i+j]=h;
                }
            }
        });
        return result;
    }
    if(OP(seed)) {
        REQUIRE(k && k<=n);
        OUTPUT(float,float32_array,kd);
        SCRATCH(float,mins,n);
        seed(x,out,mins,n,d,k);
        return result;
    }
    if(OP(update)||OP(gaussian)) {
        VIEW(3,unsigned,uint32_array,ids,ni);
        REQUIRE(ni==n && k && k<=n);
        for(size_t i=0;i<n;i++) REQUIRE(ids[i]<k);
        if(OP(update)) {
            VIEW(6,float,float32_array,old,no);
            REQUIRE(no==kd);
            OUTPUT(float,float32_array,kd);
            memcpy(out,old,4*kd);
            SCRATCH(double,sum,kd);
            SCRATCH(unsigned,count,k);
            update(x,out,ids,n,d,k,sum,count);
            return result;
        }
        OUTPUT(double,float64_array,2*kd+k);
        memset(out,0,(2*kd+k)*8);
        double *v=out+kd,*counts=v+kd;
        for(size_t i=0;i<n;i++) {
            unsigned c=ids[i];
            double count=++counts[c];
            for(unsigned j=0;j<d;j++) {
                size_t h=c*d+j;
                double delta=x[i*d+j]-out[h];
                out[h]+=delta/count;
                v[h]+=delta*(x[i*d+j]-out[h]);
            }
        }
        return result;
    }
    if(OP(bayes)) {
        VIEW(3,float,float32_array,p,np);
        REQUIRE(k && np==k+2*kd);
        OUTPUT(unsigned,uint32_array,n);
        size_t start=0;
        if(k==2) {
            if(d==8) start=bayes_binary(x,p,out,n,8);
            else if(d==16) start=bayes_binary(x,p,out,n,16);
            else start=bayes_binary(x,p,out,n,d);
        }
        for(size_t i=start;i<n;i++) {
            double best=-INFINITY;
            out[i]=0;
            for(unsigned c=0;c<k;c++) {
                double s=p[c];
                for(unsigned j=0;j<d;j++) {
                    size_t h=k+c*d+j;
                    double a=(double)x[i*d+j]-p[h];
                    s-=a*a*p[h+kd];
                }
                if(s>best) {best=s;out[i]=c;}
            }
        }
        return result;
    }
    if(OP(mst)) {
        OUTPUT(float,float32_array,3ul*n);
        SCRATCH(float,best,n);
        SCRATCH(unsigned,from,n);
        mst(x,(unsigned*)out,out+2*n,best,from,n,d);
        return result;
    }
    if(OP(dbscan)) {
        REQUIRE(n<=16384 && k>0);
        const size_t words=(n+31)/32;
        OUTPUT(int,int32_array,n);
        SCRATCH(unsigned,bits,n*words);
        SCRATCH(unsigned,stack,n);
        SCRATCH(unsigned char,core,n);
        if(n<256) radius_graph(x,bits,n,d,m);
        else dispatch_apply(32,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=n*b/32,hi=n*(b+1)/32;
            radius_rows(x+lo*d,x,bits+lo*words,hi-lo,n,d,m);
        });
        for(size_t i=0;i<n;i++) {
            unsigned count=0;
            for(size_t j=0;j<words && count<k;j++) count+=__builtin_popcount(bits[i*words+j]);
            core[i]=count>=k;
            out[i]=-1;
        }
        // Expand directly from the graph in ascending bit order. Assign each
        // point before pushing so even dense neighborhoods fit an n-item stack.
        int label=0;
        for(unsigned i=0;i<n;i++) if(out[i]<0 && core[i]) {
            unsigned top=1;
            stack[0]=i;
            out[i]=label;
            while(top) {
                const unsigned *row=bits+stack[--top]*words;
                for(unsigned j=0;j<words;j++) {
                    for(unsigned mask=row[j];mask;mask&=mask-1) {
                        unsigned id=j*32+__builtin_ctz(mask);
                        if(out[id]<0) {
                            out[id]=label;
                            if(core[id]) stack[top++]=id;
                        }
                    }
                }
            }
            label++;
        }
        return result;
    }
    VIEW(3,float,float32_array,p,np);
    REQUIRE(np%d==0 && k);
    if(OP(knn)) {
        size_t rows=np/d;
        REQUIRE(k<=rows);
        OUTPUT(unsigned,uint32_array,(size_t)n*k);
        unsigned parts=nx*rows>1000000?32:1;
        size_t stride=16ul+k;
        SCRATCH(float,best,parts*stride);
        dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=n*b/parts,hi=n*(b+1)/parts;
            knn(x+lo*d,p,out+lo*k,best+b*stride,hi-lo,rows,d,k);
        });
        return result;
    }
    REQUIRE(np==kd);
    if(OP(distances)) {
        OUTPUT(float,float32_array,(size_t)n*k);
        distances(x,p,out,n,d,k);
        return result;
    }
    if(OP(radius)) {
        napi_value r;
        REQUIRE(napi_create_double(env,useful_radius(x,p,n,d,k),&r)==napi_ok);
        return r;
    }
    REQUIRE(OP(nearest) && (!m || d>=12));
    OUTPUT(unsigned,uint32_array,n);
    const unsigned parts=nx*k>1000000?32:1;
    if(!m && k>=16 && n>=16 && d<=128 && kd<=4194304) {
        // A panel covers sixteen centers. Issue only complete four-row
        // groups here since a caller's typed array has no padding.
        SCRATCH(float,panels,((k+15ul)/16)*16*d);
        pack(p,panels,d,k);
        size_t groups=n/4;
        dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=4*(groups*b/parts),hi=4*(groups*(b+1)/parts);
            if(hi>lo) tiled(x+lo*d,panels,out+lo,hi-lo,d,k);
        });
        if(n%4) nearest(x+groups*4*d,p,out+groups*4,n%4,d,k);
        return result;
    }
    dispatch_apply(parts,DISPATCH_APPLY_AUTO,^(size_t b){
        unsigned lo=n*b/parts,hi=n*(b+1)/parts;
        if(m) bounded(x+lo*d,p,out+lo,hi-lo,d,k,m);
        else nearest(x+lo*d,p,out+lo,hi-lo,d,k);
    });
    return result;
}
NAPI_MODULE_INIT() {
    napi_value fn;
    REQUIRE(napi_create_function(env,"execute",NAPI_AUTO_LENGTH,execute,NULL,&fn)==napi_ok);
    return fn;
}
