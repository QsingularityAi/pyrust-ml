// Benchmark adapter. Read binary fixtures before starting the timers.
import * as ML from './index.mjs'
import {readFileSync} from 'node:fs'
const {name,n,m,d,opts,booster,matrix,backend='native'}=JSON.parse(process.argv[2])
const buf=readFileSync(0)
const data=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4)
const X=data.subarray(0,n*d),Q=data.subarray(n*d,(n+m)*d),y=data.subarray((n+m)*d)
const fit=[],pred=[]
const med=a=>a.sort((a,b)=>a-b)[Math.floor(a.length/2)]
const options={...opts,nFeatures:d,backend}
if(opts.init) options.init=new Float32Array(opts.init)
let out,model
if(booster) model=ML.importBooster(booster.engine,readFileSync(booster.path,'utf8'),options)
for(let i=0;i<(booster?6:4);i++) {
  if(!booster) model=new ML[name](options)
  const t0=performance.now()
  if(!booster) await model.fit(X,y)
  const t1=performance.now()
  out=m?(model.transform?await model.transform(Q,matrix?{output:'matrix'}:undefined):await model.predict(Q)):model.labels_
  const t2=performance.now()
  if(model.transform && !matrix && (!Array.isArray(out)||!(out[0] instanceof Float32Array)))
    throw Error('Expected default typed rows')
  if(matrix) {
    if(!(out instanceof ML.DenseMatrix) || out.shape[0]!==m) throw Error('Expected dense output')
    out=Array.from({length:m},(_,i)=>out.row(i))
  }
  if(i) {fit.push(t1-t0);pred.push(t2-t1)}
  if((backend==='native' && model.backend_!==backend)||out.length!==(m||n)) throw Error(name)
  if(backend==='auto' && ((!booster&&!model.fitBackend_)||(m&&!model.predictBackend_))) throw Error('Missing route')
}
console.log(JSON.stringify([med(fit),m?med(pred):null,Array.from(out,v=>ArrayBuffer.isView(v)?Array.from(v):v),[model.fitBackend_,model.predictBackend_]]))
