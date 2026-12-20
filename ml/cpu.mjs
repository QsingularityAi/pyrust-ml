async function moduleBytes() {
  const url=new URL('./nearest.wasm',import.meta.url)
  if(url.protocol==='file:' && globalThis.process?.getBuiltinModule)
    return globalThis.process.getBuiltinModule('node:fs/promises').readFile(url)
  return (await fetch(url)).arrayBuffer()
}

let wasm, pool, resident, busy = false
const page = 65536

function send(worker, data) {
  return new Promise((resolve, reject) => {
    worker.onmessage = e => resolve(e.data)
    worker.onerror = e => reject(new Error(e.message))
    worker.postMessage(data)
  })
}

async function createPool() {
  const module = await WebAssembly.compile(await (await fetch(new URL('./parallel.wasm', import.meta.url))).arrayBuffer())
  const memory = new WebAssembly.Memory({initial:32, maximum:32768, shared:true})
  const api = new WebAssembly.Instance(module, {env:{memory}}).exports
  const workers = []
  try {
    for (let i=0; i<Math.min(12,navigator.hardwareConcurrency); i++)
      workers.push(new Worker(new URL('./worker.mjs', import.meta.url), {type:'module'}))
    await Promise.all(workers.map((w,i) => send(w,{module,memory,stack:(i+3)*page})))
    return {memory,api,workers}
  } catch (e) {
    workers.forEach(w => w.terminate())
    throw e
  }
}

function reserve(memory, bytes) {
  if (bytes > 2**32) throw new RangeError('Batch exceeds wasm32 memory')
  const extra = bytes-memory.buffer.byteLength
  if (extra>0) memory.grow(Math.ceil(extra/page))
}

export async function cpu(x, centers, d, limit, token, radius) {
  const n = x.length/d, k = centers.length/d
  const tiled = k >= 16 && n >= 4
  // The last tile may read up to three extra rows. Only real rows and
  // centers participate in the result, and we reserve full panels.
  const inputBytes = tiled ? Math.ceil(n/4)*16*d : x.byteLength
  const panelBytes = Math.ceil(k/16)*64*d
  if (tiled && !busy && globalThis.crossOriginIsolated && navigator.hardwareConcurrency>1 &&
      x.length*k >= 4e6 && 32*page+inputBytes+panelBytes+centers.byteLength+n*4 < 2**31) {
    busy = true
    try {
      const {memory,api,workers} = await (pool ??= createPool())
      const start = 32*page, mid = start+inputBytes, end = mid+panelBytes
      const raw = end+4*n
      reserve(memory, raw+centers.byteLength)
      if (!token || token!==resident) new Float32Array(memory.buffer,start,x.length).set(x)
      resident=token
      new Float32Array(memory.buffer,raw,centers.length).set(centers)
      api.pack(raw,mid,d,k)
      Atomics.store(new Int32Array(memory.buffer,0,1),0,0)
      const block = Math.max(4,Math.min(1024,4*Math.ceil(n/(workers.length*32))))
      const ok = await Promise.all(workers.map(w => send(w,{start,mid,end,n,d,k,limit,block,raw,radius})))
      if (!ok.every(Boolean)) throw new RangeError('Scale features to finite f32 values')
      return new Uint32Array(memory.buffer,end,n).slice()
    } catch (e) {
      if (e instanceof RangeError) throw e
      // Retire a failed pool before another call can reuse its memory.
      const failed = await pool.catch(() => null)
      failed?.workers.forEach(w => w.terminate())
      pool = resident = undefined
      // Worker creation can be blocked by site policy. Use local Wasm below.
    } finally {
      busy = false
    }
  }
  wasm ??= moduleBytes().then(bytes => WebAssembly.instantiate(bytes))
  const api = (await wasm).instance.exports
  const {memory} = api
  const start = api.__heap_base.value
  const mid = start + inputBytes
  const end = mid + centers.byteLength
  const packed = end+4*n
  reserve(memory, packed+(tiled ? panelBytes : 0))
  new Float32Array(memory.buffer, start, x.length).set(x)
  if (!api.valid(start,x.length,limit)) throw new RangeError('Scale features to finite f32 values')
  new Float32Array(memory.buffer, mid, centers.length).set(centers)
  if (tiled) {
    api.pack(mid,packed,d,k)
    api.tiled(start,packed,end,n,d,k)
  } else api.nearest(start,mid,end,n,d,k)
  return new Uint32Array(memory.buffer, end, n).slice()
}

let compiled, idle
// Private scratch space. A fit owns its instance until the final assignment.
async function acquire(bytes) {
  compiled ??= moduleBytes().then(bytes=>WebAssembly.compile(bytes))
  const api = idle ?? new WebAssembly.Instance(await compiled).exports
  idle = null
  reserve(api.memory,api.__heap_base.value+bytes)
  return api
}

export async function pairwise(x,centers,d,op='distances') {
  const n=x.length/d, k=centers.length/d
  const api=await acquire(x.byteLength+centers.byteLength+n*k*4)
  const a=api.__heap_base.value, b=a+x.byteLength, c=b+centers.byteLength
  const mem=api.memory.buffer
  new Float32Array(mem,a,x.length).set(x)
  new Float32Array(mem,b,centers.length).set(centers)
  api[op](a,b,c,n,d,k)
  const result=new Float32Array(mem,c,n*k).slice()
  idle=api
  return result
}

export async function lloydWorkspace(x,d,k,init) {
  const n=x.length/d
  const api=await acquire(x.byteLength+12*k*d+8*n+4*k+8)
  const mem=api.memory.buffer
  const a=api.__heap_base.value, b=a+x.byteLength, c=b+4*k*d
  const sums=Math.ceil((c+4*n)/8)*8
  const counts=sums+8*k*d, old=counts+4*k
  let fresh=true
  new Float32Array(mem,a,x.length).set(x)
  if (!api.valid(a,x.length,Math.sqrt(3e38/d)/2)) throw new RangeError('Invalid features')
  const centers=new Float32Array(mem,b,k*d)
  if (init) centers.set(init)
  else api.seed(a,b,c,n,d,k)
  return {
    centers,
    radius:()=>d>=32 && d<=128 && k>=16 && k<=256 ? api.useful_radius(a,b,n,d,k) : 0,
    update(labels) {
      new Uint32Array(mem,c,n).set(labels)
      if(fresh) {
        api.update(a,b,c,n,d,k,sums,counts)
        new Uint32Array(mem,old,n).set(labels)
        fresh=false
      } else api.revise(a,b,c,n,d,k,sums,counts,old)
    },
    release() { idle=api }
  }
}

export async function residuals(labels,predictions) {
  const n=labels.length
  const api=await acquire(n*12)
  const a=api.__heap_base.value,b=a+n*4,c=b+n*4
  const mem=api.memory.buffer
  new Float32Array(mem,a,n).set(labels)
  new Float32Array(mem,b,n).set(predictions)
  if(api.pyr_residual(a,n,b,n,c,n)) throw new Error('Residual kernel rejected buffers')
  const result=new Float32Array(mem,c,n).slice()
  idle=api
  return result
}

export async function topK(x,train,d,k) {
  const n=x.length/d,m=train.length/d
  if(n*m*d>1e6) {
    const ids=await parallelRows('knn',x,train,d,k,m)
    if(ids) return ids
  }
  const api=await acquire(x.byteLength+train.byteLength+4*(n+1)*k)
  const a=api.__heap_base.value,b=a+x.byteLength,c=b+train.byteLength
  const mem=api.memory.buffer
  new Float32Array(mem,a,x.length).set(x)
  new Float32Array(mem,b,train.length).set(train)
  api.knn(a,b,c,c+4*n*k,n,m,d,k)
  const ids=new Uint32Array(mem,c,n*k).slice()
  idle=api
  return ids
}

export async function spanningTree(x,d) {
  const n=x.length/d
  const api=await acquire(x.byteLength+20*n)
  const a=api.__heap_base.value,b=a+x.byteLength,c=b+8*n
  const mem=api.memory.buffer
  new Float32Array(mem,a,x.length).set(x)
  api.mst(a,b,c,c+4*n,c+8*n,n,d)
  const edges=new Uint32Array(mem,b,2*n), weight=new Float32Array(mem,c,n)
  const result=Array.from({length:n-1},(_,i)=>[edges[2*i],edges[2*i+1],Math.sqrt(weight[i])])
  idle=api
  return result
}

export async function gram(x,mean) {
  const d=mean.length
  const api=await acquire(x.byteLength+8*(d+d*d))
  const a=api.__heap_base.value,b=a+8*d,c=b+8*d*d
  const mem=api.memory.buffer
  new Float64Array(mem,a,d).set(mean)
  new Float32Array(mem,c,x.length).set(x)
  api.gram(c,a,b,x.length/d,d)
  const result=new Float64Array(mem,b,d*d).slice()
  idle=api
  return result
}

export async function radiusGraph(x,d,eps) {
  const n=x.length/d,words=n*Math.ceil(n/32)
  if(n>=2048) {
    const graph=await parallelRows('graph',x,new Float32Array(0),d,Math.ceil(n/32),n,eps*eps)
    if(graph) return graph
  }
  const api=await acquire(x.byteLength+words*4)
  const a=api.__heap_base.value,b=a+x.byteLength
  new Float32Array(api.memory.buffer,a,x.length).set(x)
  api.radius_graph(a,b,n,d,eps*eps)
  const result=new Uint32Array(api.memory.buffer,b,words).slice()
  idle=api
  return result
}

export async function parallelRows(op,x,params,d,k,m,eps2) {
  if(busy||!globalThis.crossOriginIsolated||navigator.hardwareConcurrency<2) return null
  const n=x.length/d, tree=op==='traverse'
  const start=32*page,mid=start+8*Math.ceil(x.length/2),end=mid+params.byteLength
  const scratch=end+n*(tree?8:4*k),stride=Math.max(64,4*(tree?m:k))
  if(scratch+12*stride>=2**31) return null
  busy=true
  try {
    const {memory,workers,api}=await (pool??=createPool())
    reserve(memory,scratch+workers.length*stride)
    resident=undefined
    new Float32Array(memory.buffer,start,x.length).set(x)
    if(tree && !api.valid(start,x.length,Math.sqrt(3e38/d)/2)) return null
    new params.constructor(memory.buffer,mid,params.length).set(params)
    Atomics.store(new Int32Array(memory.buffer,0,1),0,0)
    const block=Math.max(1,Math.ceil(n/(workers.length*8)))
    await Promise.all(workers.map((w,i)=>send(w,{op,start,mid,end,n,d,k,m,block,eps2,scratch:scratch+i*stride})))
    return tree?new Float64Array(memory.buffer,end,n).slice():new Uint32Array(memory.buffer,end,n*k).slice()
  } catch {
    const failed=await pool.catch(()=>null)
    failed?.workers.forEach(w=>w.terminate())
    pool=resident=undefined
    return null
  } finally {busy=false}
}

// The main thread owns the weights. Each worker writes a different gradient
// vector; the next step starts only when all shards have finished.
export async function parallelFit(x,y,d,model) {
  if(busy||!globalThis.crossOriginIsolated||navigator.hardwareConcurrency<2) return null
  const n=y.length,q=d+1,start=32*page,mid=start+x.byteLength,end=mid+y.byteLength
  const scratch=end+q*4,stride=64*Math.ceil(q/16)
  if(scratch+12*stride>=2**31) return null
  busy=true
  try {
    const {memory,workers}=await (pool??=createPool())
    reserve(memory,scratch+workers.length*stride)
    resident=undefined
    new Float32Array(memory.buffer,start,x.length).set(x)
    new Uint32Array(memory.buffer,mid,n).set(y)
    const w=new Float32Array(memory.buffer,end,q)
    const gradients=workers.map((_,i)=>new Float32Array(memory.buffer,scratch+i*stride,q))
    const tasks=workers.map((_,i)=>{
      const first=Math.floor(n*i/workers.length),last=Math.floor(n*(i+1)/workers.length)
      return {op:'gradient',start:start+first*d*4,mid:mid+first*4,end,scratch:scratch+i*stride,
        d,n:last-first,hinge:Number(!!model.hinge)}
    })
    w.fill(0)
    for(let t=0;t<model.maxIter;t++) {
      await Promise.all(workers.map((worker,i)=>send(worker,tasks[i])))
      const rate=model.learningRate/(model.hinge?Math.sqrt(t+1):1)
      for(let j=0;j<q;j++) {
        let g=0
        for(let i=0;i<workers.length;i++) g+=gradients[i][j]
        w[j]-=rate*(g/n+(j<d?model.l2*w[j]:0))
      }
    }
    return w.slice()
  } catch {
    const failed=await pool.catch(()=>null)
    failed?.workers.forEach(w=>w.terminate())
    pool=resident=undefined
    return null
  } finally {busy=false}
}

function checked(ok) {
  if(!ok) throw new RangeError('Scale features to finite f32 values')
}

// One copy in, one compact result out. Parameter arrays are aligned before
// the input, including for odd feature counts and subarray inputs.
export async function dense(x,d,weights,mean,scale,destination) {
  const n=x.length/d,k=scale?d:weights.length/d
  const api=await acquire(x.byteLength+16*d+(weights?.byteLength||0)+n*k*4)
  const base=api.__heap_base.value, params=base+8*d
  const start=params+(scale?8*d:weights.byteLength), end=start+x.byteLength
  const mem=api.memory.buffer,limit=Math.sqrt(3e38/d)/2
  if(mean) new Float64Array(mem,base,d).set(mean)
  new Float32Array(mem,start,x.length).set(x)
  if(scale) {
    new Float64Array(mem,params,d).set(scale)
    checked(api.standardize(start,base,params,end,n,d,limit))
  } else {
    new Float32Array(mem,params,weights.length).set(weights)
    checked(api.projection(start,params,mean?base:0,end,n,d,k,limit))
  }
  const view=new Float32Array(mem,end,n*k)
  const result=destination??view.slice()
  if(destination) destination.set(view)
  idle=api
  return result
}

export async function moments(x,d) {
  const n=x.length/d, limit=Math.sqrt(3e38/d)/2
  const stride=8*(d+d*d)
  const start=32*page, base=start+8*Math.ceil(x.length/2)
  if(!busy && globalThis.crossOriginIsolated && navigator.hardwareConcurrency>1 &&
      n>=2048 && n*d*d>=1e6 && base+12*stride<2**31) {
    busy=true
    try {
      const {memory,workers}=await (pool??=createPool())
      reserve(memory,base+workers.length*stride)
      resident=undefined
      new Float32Array(memory.buffer,start,x.length).set(x)
      const sizes=[]
      const valid=await Promise.all(workers.map((worker,i)=>{
        const lo=Math.floor(n*i/workers.length),hi=Math.floor(n*(i+1)/workers.length)
        sizes.push(hi-lo)
        return send(worker,{op:'moments',start:start+4*d*lo,base:base+i*stride,n:hi-lo,d,limit})
      }))
      checked(valid.every(Boolean))
      // Merge centered scatters using the between-shard mean correction.
      const mean=new Float64Array(d),cov=new Float64Array(d*d)
      for(let i=0;i<sizes.length;i++){
        const local=new Float64Array(memory.buffer,base+i*stride,d)
        for(let j=0;j<d;j++) mean[j]+=local[j]*sizes[i]
      }
      for(let j=0;j<d;j++) mean[j]/=n
      for(let i=0;i<sizes.length;i++){
        const local=new Float64Array(memory.buffer,base+i*stride,d+d*d)
        for(let j=0;j<d;j++) {
          const a=(local[j]-mean[j])*sizes[i]
          for(let h=0;h<=j;h++) cov[j*d+h]+=local[d+j*d+h]+a*(local[h]-mean[h])
        }
      }
      return {mean,cov}
    } catch(error) {
      if(error instanceof RangeError) throw error
      const failed=await pool.catch(()=>null)
      failed?.workers.forEach(w=>w.terminate())
      pool=resident=undefined
    } finally {busy=false}
  }
  const api=await acquire(x.byteLength+stride)
  const out=api.__heap_base.value, a=out+stride,mem=api.memory.buffer
  new Float32Array(mem,a,x.length).set(x)
  checked(api.moments(a,out,n,d,limit))
  const data=new Float64Array(mem,out,d+d*d).slice()
  idle=api
  return {mean:data.subarray(0,d),cov:data.subarray(d)}
}

// Keep a private snapshot for KNN. For one-shot GPU uploads, only the
// validation pass and optional double-precision means need Wasm scratch.
export async function inspect(x,d,mode) {
  const api=await acquire(8*d+x.byteLength)
  const a=api.__heap_base.value,b=a+8*d,mem=api.memory.buffer
  const input=new Float32Array(mem,b,x.length)
  input.set(x)
  const limit=Math.sqrt(3e38/d)/2
  if(mode==='mean') checked(api.column_means(b,a,x.length/d,d,limit))
  else checked(api.valid(b,x.length,limit))
  const result=mode==='mean'?new Float64Array(mem,a,d).slice():mode==='copy'?input.slice():x
  idle=api
  return result
}

// Overlap eager row allocation with Wasm computation. Shards own whole rows.
// A busy or unavailable shared pool falls back to the local SIMD kernel.
export async function denseRows(x,d,weights,mean,scale,makeRows) {
  const n=x.length/d,k=scale?d:weights.length/d
  if(pool && !busy && globalThis.crossOriginIsolated && n>=8192 && x.length>=131072) {
    const base=32*page,params=base+8*d,start=params+(scale?8*d:weights.byteLength)
    const end=start+x.byteLength,total=end+4*n*k
    if(total<2**31) {
      busy=true
      try {
        const {memory,workers}=await pool
        reserve(memory,total)
        resident=undefined
        const mem=memory.buffer
        new Float64Array(mem,base,d).set(mean)
        if(scale) new Float64Array(mem,params,d).set(scale)
        else new Float32Array(mem,params,weights.length).set(weights)
        new Float32Array(mem,start,x.length).set(x)
        const count=Math.min(4,workers.length)
        const tasks=[]
        for(let i=0;i<count;i++) {
          const lo=Math.floor(n*i/count),hi=Math.floor(n*(i+1)/count)
          tasks.push(send(workers[i],{op:'dense',start:start+4*lo*d,base,params,
            end:end+4*lo*k,n:hi-lo,d,k,scale:!!scale,limit:Math.sqrt(3e38/d)/2}))
        }
        const flat=new Float32Array(n*k)
        const rows=makeRows(flat,k)
        checked((await Promise.all(tasks)).every(Boolean))
        flat.set(new Float32Array(mem,end,n*k))
        return rows
      } catch(error) {
        if(error instanceof RangeError) throw error
        const failed=await pool.catch(()=>null)
        failed?.workers.forEach(w=>w.terminate())
        pool=resident=undefined
      } finally {busy=false}
    }
  }
  return makeRows(await dense(x,d,weights,mean,scale),k)
}


// Put the widest arrays first to retain natural alignment for odd row counts.
export async function ols(x,d,y) {
  const count=(d+1)**2
  const api=await acquire(count*8+y.byteLength+x.byteLength)
  const mem=api.memory.buffer,out=api.__heap_base.value,b=out+count*8,a=b+y.byteLength
  new Float64Array(mem,b,y.length).set(y)
  new Float32Array(mem,a,x.length).set(x)
  checked(api.ols(a,b,out,y.length,d,Math.sqrt(3e38/d)/2))
  const stats=new Float64Array(mem,out,count).slice()
  idle=api
  return stats
}

export async function fitLocal(x,y,d,model) {
  const n=y.length,packed=d===8 && n%4===0
  const api=await acquire((packed?36*n:0)+x.byteLength+4*n+8*(d+1))
  const mem=api.memory.buffer,base=api.__heap_base.value,a=base+(packed?36*n:0)
  const b=a+x.byteLength,w=b+4*n
  new Float32Array(mem,a,x.length).set(x)
  new Uint32Array(mem,b,n).set(y)
  api.binary_fit(a,b,w,n,d,!!model.hinge,model.maxIter,model.learningRate,model.l2,packed?base:0)
  const result=new Float32Array(mem,w,d+1).slice()
  idle=api
  return result
}

export async function scoreLocal(x,p,d,k,classes=0) {
  const trees=p instanceof Float64Array,n=x.length/d
  const Type=trees?Float64Array:Uint32Array
  const api=await acquire(p.byteLength+x.byteLength+n*Type.BYTES_PER_ELEMENT+4*classes)
  const mem=api.memory.buffer,b=api.__heap_base.value,out=b+p.byteLength
  const result=new Type(mem,out,n),a=out+result.byteLength
  new p.constructor(mem,b,p.length).set(p)
  new Float32Array(mem,a,x.length).set(x)
  if(trees) {
    checked(api.valid(a,x.length,Math.sqrt(3e38/d)/2))
    api.traverse(a,b,out,n,d,k,classes,a+x.byteLength)
  }
  else api.bayes(a,b,out,n,d,k)
  idle=api
  return result.slice()
}

export async function scaleStats(x,d) {
  const api=await acquire(x.byteLength+16*d)
  const out=api.__heap_base.value,a=out+16*d,mem=api.memory.buffer
  new Float32Array(mem,a,x.length).set(x)
  checked(api.scale_stats(a,out,x.length/d,d,Math.sqrt(3e38/d)/2))
  const stats=new Float64Array(mem,out,2*d).slice()
  idle=api
  return stats
}
