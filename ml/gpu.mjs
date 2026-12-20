// Kernels use a flat index spanning a 2-D dispatch. Each call leases its own
// buffers until readback finishes. Keep a bounded cache across interleaved fits and predictions.
let ready
async function init() {
  const adapter=await navigator.gpu?.requestAdapter()
  if(!adapter) throw Error('WebGPU unavailable')
  const device=await adapter.requestDevice()
  device.lost.then(()=>{ready=undefined})
  return {device,pipelines:new Map(),pool:new Map(),poolBytes:0,bindings:new WeakMap()}
}
export async function run(x,p,length,body,threads=length,integer=false,prepare=null,vector=false,shared='') {
  const state=await (ready??=init())
  const {device,pipelines}=state
  const groups=Math.ceil(threads/128),cols=Math.min(groups,65535)
  if(!Number.isSafeInteger(length)||length<=0||Math.max(x.byteLength,p.byteLength,length*4)>
      device.limits.maxStorageBufferBindingSize || threads>0xffffffff)
    throw RangeError('WebGPU batch exceeds device limit')
  // Transform buffers have exactly one or two outputs per invocation.
  // Derive this bound on device so varying batch sizes share one pipeline.
  const scalar=vector?'vec4f':'f32'
  const bound=vector?'arrayLength(&out)':prepare ? `arrayLength(&out)/${length/threads}u` : `${threads}u`
  const code=`
    @group(0) @binding(0) var<storage,read> x:array<${scalar}>;
    @group(0) @binding(1) var<storage,read> p:array<${scalar}>;
    @group(0) @binding(2) var<storage,read_write> out:array<${integer?'u32':scalar}>;
    ${shared}
    @compute @workgroup_size(128)
    fn main(@builtin(global_invocation_id) gid:vec3u) {
      let i=gid.x+gid.y*8388480u;
      ${shared?'':`if(i>=${bound}){return;}`}
      ${body}
    }`
  if(!pipelines.has(code)) {
    if(pipelines.size>=64) pipelines.delete(pipelines.keys().next().value)
    pipelines.set(code,device.createComputePipelineAsync({layout:'auto',
      compute:{module:device.createShaderModule({code}),entryPoint:'main'}}))
  }
  const pipeline=await pipelines.get(code)
  const U=GPUBufferUsage
  const sizes=[x.byteLength,p.byteLength,4*length,4*length]
  const key=sizes.join(','),bytes=sizes.reduce((a,b)=>a+b,0)
  let buffers=state.pool.get(key)
  if(buffers){
    state.pool.delete(key)
    state.poolBytes-=bytes
  }
  buffers??=[U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_SRC,U.COPY_DST|U.MAP_READ]
    .map((usage,j)=>device.createBuffer({usage,size:sizes[j]}))
  const [a,b,c,r]=buffers
  try {
    device.queue.writeBuffer(a,0,x)
    let binding=state.bindings.get(buffers)
    if(binding?.pipeline!==pipeline) {
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:[a,b,c].map((buffer,binding)=>({binding,resource:{buffer}}))})
      binding={pipeline,group}
      state.bindings.set(buffers,binding)
    }
    // Only transform parameters are private immutable snapshots. Keep a
    // bounded snapshot with the exact leased buffer, never with the model.
    if(!prepare || !binding.params || !equalParams(binding.params,p)) {
      binding.params=null
      device.queue.writeBuffer(b,0,p)
      if(prepare && p.byteLength<=4096) binding.params=p
    }
    const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0,binding.group)
    pass.dispatchWorkgroups(cols,Math.ceil(groups/cols))
    pass.end()
    encoder.copyBufferToBuffer(c,0,r,0,c.size)
    device.queue.submit([encoder.finish()])
    const mapped=r.mapAsync(GPUMapMode.READ)
    // Build the result views while the adapter processes the command.
    // Do not publish them until both the validation and readback finish.
    if(prepare) {
      const [,result]=await Promise.all([mapped,prepare(length)])
      const src=new Float32Array(r.getMappedRange())
      if(result.scatter) result.scatter(src)
      else result.flat.set(src)
      r.unmap()
      return result.output
    }
    await mapped
    const Type=integer?Uint32Array:Float32Array
    const output=new Type(r.getMappedRange()).slice()
    r.unmap()
    return output
  } finally {
    if(!state.pool.has(key)&&r.mapState==='unmapped'&&bytes<=64*1024*1024) {
      while(state.pool.size>=6 || state.poolBytes+bytes>64*1024*1024) {
        const [old,items]=state.pool.entries().next().value
        state.pool.delete(old)
        for(const item of items){state.poolBytes-=item.size;item.destroy()}
      }
      state.pool.set(key,buffers)
      state.poolBytes+=bytes
    } else buffers.forEach(b=>b.destroy())
  }
}

// Only row-independent transforms can share a dispatch. Their parameters
// are already private snapshots. Compare bits, including signed zero.
let pending
function equalParams(a,b) {
  if(a.length!==b.length) return false
  const u=new Uint32Array(a.buffer,a.byteOffset,a.length)
  const v=new Uint32Array(b.buffer,b.byteOffset,b.length)
  for(let i=0;i<u.length;i++) if(u[i]!==v[i]) return false
  return true
}
function submitRows(x,p,length,body,threads,prepare,vector=false) {
  const bytes=x.byteLength+4*length
  if(bytes>1048576) return run(x,p,length,body,threads,false,prepare,vector)
  let batch=pending
  if(!batch || batch.body!==body || batch.bytes+bytes>4194304 ||
      batch.jobs.length>=64 || !equalParams(batch.p,p)) {
    batch=pending={body,p,bytes:0,jobs:[]}
    queueMicrotask(async()=>{
      if(pending===batch) pending=undefined
      const jobs=batch.jobs
      try {
        if(jobs.length===1) {
          jobs[0].resolve(await run(x,p,length,body,threads,false,prepare,vector))
          return
        }
        const input=new Float32Array(jobs.reduce((n,j)=>n+j.x.length,0))
        let offset=0,count=0,work=0
        for(const j of jobs) {
          input.set(j.x,offset)
          offset+=j.x.length
          count+=j.length
          work+=j.threads
        }
        await run(input,p,count,body,work,false,async()=>{
          // Validate independently while waiting for the shared mapping.
          for(const j of jobs) {
            try {j.result=await j.prepare(j.length)}
            catch(e) {j.reject(e)}
          }
          return {scatter(src) {
            let start=0
            for(const j of jobs) {
              if(j.result) {
                j.result.flat.set(src.subarray(start,start+j.length))
                j.resolve(j.result.output)
              }
              start+=j.length
            }
          }}
        },vector)
      } catch(e) {for(const j of jobs) j.reject(e)}
    })
  }
  batch.bytes+=bytes
  return new Promise((resolve,reject)=>batch.jobs.push({x,length,threads,prepare,resolve,reject}))
}

// Row-independent score kernels have the same dispatch/readback contract
// as transforms. The caller supplies a private copy of the parameters.
function prepareScores(length) {
  const flat=new Float32Array(length)
  return {flat,output:flat}
}
export function scoreRows(x,p,length,body) {
  if(x.byteLength>262144 || p.byteLength>262144) return run(x,p,length,body)
  return submitRows(x,p,length,body,length,prepareScores)
}

export function scaleRows(x,p,d,prepare) {
  const vector=d%4===0, width=vector?d/4:d
  return submitRows(x,p,x.length,`
      let j=i%${width}u;out[i]=(x[i]-p[j])/p[j+${width}u]; // columns ${d}`,
      vector?x.length/4:x.length,prepare,vector)
}

export function project(x,w,d,mean,prepare=null) {
  const k=w.length/d
  const p=new Float32Array(w.length+(mean?d:0))
  p.set(w)
  if(mean) p.set(mean,w.length)
  if(mean && k===2 && d<=64) {
    // One invocation per query. Preserve the left-to-right order of each sum.
    return submitRows(x,p,x.length/d*2,`
      let a=i*${d}u;
      var s=vec2f(0);
      for(var j=0u;j<${d}u;j++){
        let v=x[a+j]-p[${w.length}u+j];
        s+=v*vec2f(p[j],p[${d}u+j]);
      }
      out[i*2u]=s.x;
      out[i*2u+1u]=s.y;`,x.length/d,prepare)
  }
  const body=`
    let a=(i/${k}u)*${d}u;
    let b=(i%${k}u)*${d}u;
    var s=0.0;
    for(var j=0u;j<${d}u;j++){
      s+=(x[a+j]${mean?'-p['+w.length+'u+j]':''})*p[b+j];
    }
    out[i]=s;`
  const size=x.length/d*k
  return prepare?submitRows(x,p,size,body,size,prepare):scoreRows(x,p,size,body)
}

// Two-stage reductions keep the short final accumulation in double precision.
export async function reduce(x,p,n,width,body) {
  const chunks=Math.ceil(n/128)
  const partial=await run(x,p,chunks*width,`
    let h=i%${width}u;
    let start=i/${width}u*128u;
    var sum=0.0;
    for(var row=start;row<min(start+128u,${n}u);row++){ ${body} }
    out[i]=sum;`)
  const sums=new Float64Array(width)
  for(let i=0;i<partial.length;i+=width)
    for(let j=0;j<width;j++) sums[j]+=partial[i+j]
  return sums
}
// One invocation computes a 4x4 cross-product tile. Only lower triangular
// tiles are scheduled. Keep each accumulator's row order unchanged.
async function tiledGram(x,mean) {
  const d=mean.length,n=x.length/d,blocks=d/4,tiles=blocks*(blocks+1)/2
  const params=new Float32Array(d+2*tiles)
  params.set(mean)
  let t=d
  for(let a=0;a<d;a+=4) for(let b=0;b<=a;b+=4) {
    params[t++]=a
    params[t++]=b
  }
  const threads=tiles*Math.ceil(n/128)
  const partial=await run(x,params,threads*16,`
    let h=${d}u+2u*(i%${tiles}u);
    let a=u32(p[h]);let b=u32(p[h+1u]);
    let start=i/${tiles}u*128u;
    let u=vec4f(p[a],p[a+1u],p[a+2u],p[a+3u]);
    let v=vec4f(p[b],p[b+1u],p[b+2u],p[b+3u]);
    var s0=vec4f(0);var s1=vec4f(0);var s2=vec4f(0);var s3=vec4f(0);
    for(var r=start;r<min(start+128u,${n}u);r++){
      let j=r*${d}u+a;
      let k=r*${d}u+b;
      let l=vec4f(x[j],x[j+1u],x[j+2u],x[j+3u])-u;
      let right=vec4f(x[k],x[k+1u],x[k+2u],x[k+3u])-v;
      s0+=l.x*right;s1+=l.y*right;s2+=l.z*right;s3+=l.w*right;
    }
    for(var j=0u;j<4u;j++){
      let o=i*16u+j;
      out[o]=s0[j];out[o+4u]=s1[j];out[o+8u]=s2[j];out[o+12u]=s3[j];
    }`,threads)
  const sums=new Float64Array(tiles*16)
  for(let offset=0;offset<partial.length;offset+=sums.length)
    for(let j=0;j<sums.length;j++) sums[j]+=partial[offset+j]
  const result=new Float64Array(d*d)
  for(let h=0;h<tiles;h++) {
    const a=params[d+2*h],b=params[d+2*h+1]
    for(let j=0;j<4;j++) for(let k=0;k<4;k++) result[(a+j)*d+b+k]=sums[h*16+j*4+k]
  }
  return result
}

export function gramGPU(x,mean) {
  if(mean.length%4===0 && x.length>=32768) return tiledGram(x,mean)
  const d=mean.length
  return reduce(x,Float32Array.from(mean),x.length/d,d*d,`
    let a=h/${d}u; let b=h%${d}u;
    if(b>a){break;}
    sum+=(x[row*${d}u+a]-p[a])*(x[row*${d}u+b]-p[b]);`)
}

// Keep the same 16-row partials and 128-lane reduction order as binaryFit.
// One workgroup can synchronize all optimizer steps without queue round trips.
async function compactBinary(x,labels,d,model) {
  const n=labels.length,q=d+1
  const p=new Float32Array(n+3)
  p.set(labels)
  p[n]=model.learningRate
  p[n+1]=model.l2
  p[n+2]=model.maxIter
  // The unused lanes contribute only zeros. Emit constant strides so
  // the shader can replace division and remainder with shifts and masks.
  const width=2**Math.ceil(Math.log2(Math.ceil(n/16)))
  let reduction=''
  for(let h=width/2;h>=1;h/=2) {
    reduction+=`
        workgroupBarrier();
        for(var t=lane;t<${h*q}u;t+=128u){
          let offset=(t/${h}u)*${width}u+t%${h}u;
          partial[offset]+=partial[offset+${h}u];
        }`
  }
  return run(x,p,q,`
      let lane=i;
      for(var epoch=0u;epoch<u32(p[${n+2}u]);epoch++){
        var g:array<f32,${q}>;
        for(var r=lane*16u;r<min(lane*16u+16u,${n}u);r++){
          let a=r*${d}u;
          var z=weights[${d}u];
          for(var j=0u;j<${d}u;j++){z+=x[a+j]*weights[j];}
          let s=2.0*p[r]-1.0;
          let e=${model.hinge?'select(0.0,-s,z*s<1.0)':'1.0/(1.0+exp(-2.0*z))-p[r]'};
          for(var j=0u;j<${d}u;j++){g[j]+=e*x[a+j];}
          g[${d}u]+=e;
        }
        if(lane<${width}u){
          for(var j=0u;j<${q}u;j++){partial[j*${width}u+lane]=g[j];}
        }
        ${reduction}
        workgroupBarrier();
        if(lane<${q}u) {
          let rate=p[${n}u]${model.hinge?'/sqrt(f32(epoch)+1.0)':''};
          let reg=select(0.0,p[${n+1}u]*weights[lane],lane<${d}u);
          weights[lane]-=rate*(partial[lane*${width}u]/${n}.0+reg);
        }
        workgroupBarrier();
      }
      if(lane<${q}u){out[lane]=weights[lane];}
    `,128,false,null,false,`
    var<workgroup> partial:array<f32,${width*q}>;
    var<workgroup> weights:array<f32,${q}>;`)
}

// Binary softmax and one-vs-rest hinge have antisymmetric weights. Fit one
// side in device memory with two ordered dispatches per gradient step.
export async function binaryFit(x,labels,d,model) {
  if(labels.length<=2048 && d<=30 && model.maxIter<=256)
    return compactBinary(x,labels,d,model)
  const {device,pipelines}=await (ready??=init())
  const n=labels.length,q=d+1,chunks=Math.ceil(n/16)
  const params=`
    @group(0) @binding(0) var<storage,read> x:array<f32>;
    @group(0) @binding(1) var<storage,read> y:array<u32>;
    @group(0) @binding(2) var<storage,read_write> w:array<f32>;
    @group(0) @binding(3) var<storage,read_write> grad:array<f32>;`
  const partial=params+`
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      if(id.x>=${chunks}u){return;}
      var g:array<f32,${q}>;
      for(var r=id.x*16u;r<min(id.x*16u+16u,${n}u);r++){
        let a=r*${d}u;
        var z=w[${d}u];
        for(var j=0u;j<${d}u;j++){z+=x[a+j]*w[j];}
        let s=2.0*f32(y[r])-1.0;
        let e=${model.hinge?'select(0.0,-s,z*s<1.0)':'1.0/(1.0+exp(-2.0*z))-f32(y[r])'};
        for(var j=0u;j<${d}u;j++){g[j]+=e*x[a+j];}
        g[${d}u]+=e;
      }
      for(var j=0u;j<${q}u;j++){grad[id.x*${q}u+j]=g[j];}
    }`
  const update=params+`
    var<workgroup> tmp:array<f32,128>;
    @compute @workgroup_size(128)
    fn main(@builtin(local_invocation_index) t:u32,@builtin(workgroup_id) id:vec3u) {
      let j=id.x;
      var s=0.0;
      for(var h=t;h<${chunks}u;h+=128u){s+=grad[h*${q}u+j];}
      tmp[t]=s;
      for(var h=64u;h>0u;h/=2u){
        workgroupBarrier();
        if(t<h){tmp[t]+=tmp[t+h];}
      }
      if(t==0u){
        let rate=f32(${model.learningRate})${model.hinge?'/sqrt(w['+q+'u+j]+1.0)':''};
        let reg=select(0.0,f32(${model.l2})*w[j],j<${d}u);
        w[j]-=rate*(tmp[0]/f32(${n})+reg);
        w[${q}u+j]+=1.0;
      }
    }`
  const programs=await Promise.all([partial,update].map(code=>{
    if(!pipelines.has(code)) {
      if(pipelines.size>=64) pipelines.delete(pipelines.keys().next().value)
      pipelines.set(code,device.createComputePipelineAsync({layout:'auto',
        compute:{module:device.createShaderModule({code}),entryPoint:'main'}}))
    }
    return pipelines.get(code)
  }))
  const U=GPUBufferUsage
  const sizes=[x.byteLength,labels.byteLength,8*q,4*chunks*q,4*q]
  if(Math.max(...sizes)>device.limits.maxStorageBufferBindingSize) throw RangeError('Training batch too large')
  const buffers=[U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_SRC,U.STORAGE,U.MAP_READ|U.COPY_DST]
    .map((usage,i)=>device.createBuffer({size:sizes[i],usage}))
  try {
    device.queue.writeBuffer(buffers[0],0,x)
    device.queue.writeBuffer(buffers[1],0,labels)
    const groups=programs.map((prog,i)=>device.createBindGroup({layout:prog.getBindGroupLayout(0),
      entries:buffers.slice(0,4).map((buffer,binding)=>({binding,resource:{buffer}})).slice(i?2:0)}))
    const enc=device.createCommandEncoder(),pass=enc.beginComputePass()
    for(let t=0;t<model.maxIter;t++) for(let j=0;j<2;j++) {
      pass.setPipeline(programs[j])
      pass.setBindGroup(0,groups[j])
      pass.dispatchWorkgroups(j?q:Math.ceil(chunks/64))
    }
    pass.end()
    enc.copyBufferToBuffer(buffers[2],0,buffers[4],0,q*4)
    device.queue.submit([enc.finish()])
    await buffers[4].mapAsync(GPUMapMode.READ)
    return new Float32Array(buffers[4].getMappedRange()).slice()
  } finally {buffers.forEach(b=>b.destroy())}
}
