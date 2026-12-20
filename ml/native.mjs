// Loaded lazily. Browser imports never resolve Node built-ins.
let binding,available
function loadBinding() {
  const module=globalThis.process?.getBuiltinModule?.('node:module')
  if(!module) throw Error('The native backend requires ARM64 macOS and Node 22.3 or newer')
  return module.createRequire(import.meta.url)('./pyrust.node')
}
export function nativeAvailable() {
  if(available!==undefined) return available
  if(globalThis.process?.platform!=='darwin'||globalThis.process?.arch!=='arm64') return available=false
  try {binding??=loadBinding();return available=true}
  catch {return available=false}
}
export function native(op,x,d,params=x,k=0,m=0,extra=x) {
  binding??=loadBinding()
  return binding(op,x,d,params,k,m,extra)
}
export function nativeLloyd(x,d,k,init) {
  const centers=init?.slice()??native('seed',x,d,x,k)
  return {
    centers,
    radius:()=>d>=32 && d<=128 && k>=16 && k<=256 ? native('radius',x,d,centers,k):0,
    update(ids) {centers.set(native('update',x,d,ids,k,0,centers))},
    release() {}
  }
}
