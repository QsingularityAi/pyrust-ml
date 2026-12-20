import {native} from './native.mjs'
import square from './square.mjs'
import {cpu} from './cpu.mjs'

// Specialize common widths to keep each query in registers across centers.
// For wide inputs use a bounded-size shader with a runtime feature loop.
function shader(d,bounded) {
  const vector = d%4 === 0
  const type = vector ? 'vec4f' : 'f32'
  const width = vector ? d/4 : d
  const fixed = width <= 32
  const indices = Array.from({length:fixed ? width : 0}, (_,i)=>i)
  const invalid = v => vector
    ? `any((bitcast<vec4u>(${v}) & vec4u(0x7fffffffu)) > vec4u(params.y))`
    : `(bitcast<u32>(${v}) & 0x7fffffffu) > params.y`
  return `
${square.replaceAll('f32', type)}
@group(0) @binding(0) var<storage,read> x: array<${type}>;
@group(0) @binding(1) var<storage,read> centers: array<${type}>;
@group(0) @binding(2) var<storage,read_write> labels: array<u32>;
@group(0) @binding(3) var<uniform> params: vec4u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) pos: vec3u) {
  let row = pos.x;
  if (row >= arrayLength(&labels)) { return; }
  let d = ${fixed ? width+'u' : 'params.x'};
  var bad = false;
  ${fixed ? indices.map(i=>`
    let v${i} = x[row*d+${i}u];
    bad = bad | (${invalid('v'+i)});`).join('') : `
    for (var j = 0u; j < d; j++) {
      bad = bad | (${invalid('x[row*d+j]')});
    }`}
  if (bad) { labels[row] = 0xffffffffu; return; }
  ${bounded ? `
    var candidate = 0u;
    var partialBest = 3.4e38;
    for (var b=0u; b<arrayLength(&centers); b+=d) {
      let s = square(v0,centers[b])+square(v1,centers[b+1u])+square(v2,centers[b+2u]);
      let score = (s.x+s.y)+(s.z+s.w);
      if(score<partialBest){partialBest=score;candidate=b;}
    }
    var total=vec4f(0.0);
    ${indices.map(i=>`total += square(v${i},centers[candidate+${i}u]);`).join('\n')}
    if ((total.x+total.y)+(total.z+total.w)<bitcast<f32>(params.z)) {
      labels[row]=candidate/d;
      return;
    }` : ''}
  var best = 3.4e38;
  var second = best;
  var winner = 0u;
  for (var b = 0u; b < arrayLength(&centers); b += d) {
    var sum = ${type}(0.0);
    ${fixed ? indices.map(i=>`sum += square(v${i}, centers[b+${i}u]);`).join('\n') : `
    for (var j = 0u; j < d; j++) {
      sum += square(x[row*d+j], centers[b+j]);
    }`}
    let score = ${vector ? '(sum.x + sum.y) + (sum.z + sum.w)' : 'sum'};
    second = min(second, max(score, best));
    if (score < best) {
      best = score;
      winner = b/d;
    }
  }
  labels[row] = select(winner, 0xfffffffeu, second <= best*1.00001);
}`
}

let gpuReady
async function initGPU() {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('WebGPU unavailable')
  const device = await adapter.requestDevice()
  device.lost.then(() => { gpuReady = undefined })
  return {device, pipelines:new Map()}
}

function workspace(device,pipeline,x,centers,n,d,limit) {
  const U = GPUBufferUsage
  const buffers = []
  function allocate(size, usage) {
    const buffer = device.createBuffer({size, usage})
    buffers.push(buffer)
    return buffer
  }
  const input = allocate(x.byteLength, U.STORAGE | U.COPY_DST)
  const weights = allocate(centers.byteLength, U.STORAGE | U.COPY_DST)
  const output = allocate(n*4, U.STORAGE | U.COPY_SRC)
  const params = allocate(16, U.UNIFORM | U.COPY_DST)
  const bits = new Uint32Array([d%4===0 ? d/4 : d,0,0,0])
  new Float32Array(bits.buffer)[1] = limit
  device.queue.writeBuffer(params,0,bits)
  const bind = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({binding, resource: {buffer}}))})
  const read = allocate(n*4, U.MAP_READ | U.COPY_DST)
  return {input,weights,output,bind,read,d,params,pipeline,destroy:()=>buffers.forEach(b=>b.destroy())}
}

async function gpu(x, centers, d, limit, token, radius) {
  const state = await (gpuReady ??= initGPU())
  const {device, pipelines} = state
  const n = x.length/d
  const groups = Math.ceil(n/64)
  if (groups > device.limits.maxComputeWorkgroupsPerDimension ||
      Math.max(x.byteLength, centers.byteLength) > device.limits.maxStorageBufferBindingSize)
    throw new RangeError('Batch exceeds WebGPU limits')
  const width = d%4===0 ? d/4 : d
  const bounded = radius>0 && d%4===0 && d<=128
  const key = bounded ? "bounded"+d : width<=32 ? d : d%4===0 ? -4 : -1
  if (!pipelines.has(key)) pipelines.set(key, device.createComputePipelineAsync({
    layout:'auto', compute:{module:device.createShaderModule({code:shader(d,bounded)}),entryPoint:'main'}
  }))
  const pipeline = await pipelines.get(key)
  // Lease one scratch set per in-flight call. Reuse features only inside a single fit.
  let work = state.free
  state.free = null
  if (work && (work.pipeline !== pipeline || work.d !== d || work.input.size !== x.byteLength ||
               work.weights.size !== centers.byteLength)) {
    work.destroy()
    work = null
  }
  work ??= workspace(device,pipeline,x,centers,n,d,limit)
  const {input,weights,output,bind,read} = work
  try {
    if (!token || token!==work.resident) device.queue.writeBuffer(input,0,x)
    work.resident=token
    if (bounded) device.queue.writeBuffer(work.params,8,new Float32Array([radius]))
    device.queue.writeBuffer(weights,0,centers)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bind)
    pass.dispatchWorkgroups(groups)
    pass.end()
    encoder.copyBufferToBuffer(output, 0, read, 0, n*4)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const result = new Uint32Array(read.getMappedRange()).slice()
    read.unmap()
    return result
  } finally {
    if (state.free || read.mapState !== 'unmapped') work.destroy()
    else state.free = work
  }
}

export async function assign(model, x, centers, d, token, radius=0) {
  if(model.backend==='native') {
    model.backend_='native'
    return refine(native('nearest',x,d,centers,centers.length/d,radius),x,centers,d)
  }
  const limit = Math.sqrt(3e38/d)/2
  if(model.backend==='gpu') {
    const result=await gpu(x,centers,d,limit,token,radius)
    model.backend_='gpu'
    return refine(result,x,centers,d)
  }
  const result = await cpu(x, centers, d, limit, token, radius)
  model.backend_ = 'cpu'
  return refine(result,x,centers,d)
}

// Both kernels flag close contests so that f32 accumulation order does
// not decide the winner. Compare all centers again in double precision.
function refine(ids,x,centers,d) {
  for (let i=0; i<ids.length; i++) {
    if (ids[i] < 0xfffffffe) continue
    if (ids[i] === 0xffffffff) throw new RangeError('Scale features to finite f32 values')
    let best = Infinity
    for (let b=0; b<centers.length; b+=d) {
      let score = 0
      for (let j=0; j<d; j++) score += (x[i*d+j]-centers[b+j])**2
      if (score < best) {
        best = score
        ids[i] = b/d
      }
    }
  }
  return ids
}
