#pragma once
#include <stddef.h>
// ARM64. Counts are in elements. Pass valid, naturally aligned contiguous
// buffers and fitted parameters. k=0 selects double scales. k>0 selects
// k by d row-major float PCA components. Discard output on failure (0).
__attribute__((visibility("default")))
int pyr_transform(const float *x,size_t nx,const double *mean,size_t d,
                  const void *params,size_t count,unsigned k,float *out,size_t capacity);
