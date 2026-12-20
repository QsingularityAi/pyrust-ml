// Mirrors the repeated-query centroid tests with identical binary inputs.
import {readFileSync} from 'node:fs'
import {KMeans,NearestCentroid} from './index.mjs'
const [mode,...params]=process.argv.slice(2)
const [n,d,k,repeats]=params.map(Number)
const bytes=readFileSync(0)
const a=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)
const backend='native',ref=a.subarray(-n)
const median=values=>values.sort((a,b)=>a-b)[values.length>>1]
if(mode==='kmeans') {
  const init=a.subarray(0,k*d),x=a.subarray(k*d,-n)
  const model=new KMeans({backend,nFeatures:d,nClusters:k,init,maxIter:30})
  const fit=[],pred=[],reuse=[]
  for(let i=0;i<7;i++) {
    const start=performance.now()
    await model.fit(x)
    const mid=performance.now()
    const y=await model.predict(x)
    const end=performance.now()
    if(i>=2) {fit.push(mid-start);pred.push(end-mid)}
    if(y.length!==n||y.some((v,j)=>v!==model.labels_[j])) throw Error('Native prediction mismatch')
  }
  const snapshot=model.prepare(x)
  for(let i=0;i<7;i++){
    const start=performance.now()
    const y=await snapshot.predict()
    if(i>=2) reuse.push(performance.now()-start)
    if(y.some((v,j)=>v!==model.labels_[j])) throw Error('Native snapshot mismatch')
  }
  console.log(JSON.stringify([median(fit),median(pred),model.n_iter_,Array.from(model.centers_),
    median(reuse),model.labels_.filter((v,j)=>v!==ref[j]).length]))
} else {
  const model=new NearestCentroid({backend,nFeatures:d})
  await model.fit(a.subarray(0,4*k*d),Array.from({length:4*k},(_,i)=>i%k))
  const x=a.subarray(4*k*d,-n),times=[]
  let y
  for(let i=0;i<11;i++) {
    const start=performance.now()
    for(let j=0;j<repeats;j++) y=await model.predict(x)
    if(i>=2) times.push((performance.now()-start)/repeats)
  }
  if(y.length!==n) throw Error('Native prediction length')
  console.log(JSON.stringify({ms:median(times),mismatches:y.flatMap((v,i)=>v!==ref[i]?[[i,v]]:[])}))
}
