#include "neon.h"
#include "transforms.h"
#include "native.h"

static int overlaps(const void *p,size_t len,const void *q,size_t size) {
    uintptr_t a=(uintptr_t)p,b=(uintptr_t)q;
    return a<=b ? b-a<len : a-b<size;
}

int pyr_transform(const float *x,size_t nx,const double *mean,size_t d,
                  const void *params,size_t count,unsigned k,float *out,size_t capacity) {
    if(!x || !mean || !params || !out || !d || !nx || nx%d || k>d ||
       nx>UINT32_MAX || count>UINT32_MAX || count!=d*(k?k:1)) return 0;
    size_t n=nx/d, total=n*(k?k:d);
    if(capacity<total || overlaps(out,total*4,x,nx*4) ||
       overlaps(out,total*4,mean,d*8) || overlaps(out,total*4,params,count*(k?4:8))) return 0;
    for(size_t i=0;i<d;i++) if(!isfinite(mean[i])) return 0;
    float limit=sqrt(3e38/d)/2;
    if(k) {
        for(size_t i=0;i<count;i++) if(!isfinite(((const float*)params)[i])) return 0;
        return projection(x,params,mean,out,n,d,k,limit);
    }
    for(size_t i=0;i<d;i++) {
        double s=((const double*)params)[i];
        if(!isfinite(s) || s<=0) return 0;
    }
    return standardize(x,mean,params,out,n,d,limit);
}
