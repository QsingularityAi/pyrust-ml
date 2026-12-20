let api, control
onmessage = ({data}) => {
  if (data.module) {
    const {module, memory, stack} = data
    api = new WebAssembly.Instance(module, {env:{memory}}).exports
    api.__stack_pointer.value = stack
    control = new Int32Array(memory.buffer, 0, 1)
  } else if(data.op==='dense') {
    const {start,base,params,end,n,d,k,scale,limit}=data
    return postMessage(!!(scale?api.standardize(start,base,params,end,n,d,limit):
      api.projection(start,params,base,end,n,d,k,limit)))
  } else if(data.op==='moments') {
    return postMessage(!!api.moments(data.start,data.base,data.n,data.d,data.limit))
  } else if(data.op==="gradient") {
    api.gradient(data.start,data.mid,data.end,data.scratch,data.n,data.d,data.hinge)
  } else {
    const {start, mid, end, n, d, k, limit, block, raw, radius} = data
    // Dynamic chunks accommodate CPUs with performance and efficiency cores.
    for (;;) {
      const i = Atomics.add(control, 0, block)
      if (i >= n) break
      const size = Math.min(block, n-i)
      const x = start + 4*i*d
      if(data.op==='graph') {
        api.radius_rows(x,start,end+4*i*k,size,data.m,d,data.eps2)
        continue
      }
      if(data.op==='knn') {
        api.knn(x,mid,end+4*i*k,data.scratch,size,data.m,d,k)
        continue
      }
      if(data.op==='traverse') {
        api.traverse(x,mid,end+8*i,size,d,k,data.m,data.scratch)
        continue
      }
      if (!api.valid(x, size*d, limit)) return postMessage(false)
      if (radius) api.bounded(x,raw,end+4*i,size,d,k,radius)
      else api.tiled(x, mid, end+4*i, size, d, k)
    }
  }
  postMessage(true)
}
