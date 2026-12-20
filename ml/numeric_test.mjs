// Exercise both SIMD tile and tail paths, with offsets, concurrent calls
// and large means. Check against a separate scalar double precision formula.
import {PCA,StandardScaler,KNeighborsRegressor,LinearRegression,LogisticRegression,LinearSVC,GaussianNB,GradientBoostingRegressor,RandomForestRegressor} from './index.mjs'
import {moments} from './cpu.mjs'
function assert(ok) {if(!ok) throw Error('Numerical regression')}
async function rejects(f) {
  try{await f()}catch(e){if(e instanceof RangeError)return;throw e}
  throw Error('Accepted invalid input')
}
// Independent double-precision reference for both the packed and generic
// binary solvers. Round each weight update just as in the original JS loop.
async function localSolvers() {
  for(const n of [127,128,1024]) {
    const x=Float32Array.from({length:8*n+1},(_,i)=>Math.sin(i*i/111)).subarray(1)
    const labels=Uint32Array.from({length:n},(_,i)=>Number(x[8*i]>x[8*i+2]))
    for(const T of [LinearSVC,LogisticRegression]) {
      const model=await new T({backend:'cpu',nFeatures:8}).fit(x,labels)
      const w=new Float32Array(9)
      for(let t=0;t<model.maxIter;t++) {
        const g=new Float64Array(9)
        for(let i=0;i<n;i++) {
          let z=w[8]
          for(let j=0;j<8;j++) z+=x[8*i+j]*w[j]
          const sign=labels[i]*2-1
          const e=T===LinearSVC?(sign*z<1?-sign:0):1/(1+Math.exp(-2*z))-labels[i]
          for(let j=0;j<8;j++) g[j]+=e*x[8*i+j]
          g[8]+=e
        }
        const rate=model.learningRate/(T===LinearSVC?Math.sqrt(t+1):1)
        for(let j=0;j<=8;j++) w[j]-=rate*(g[j]/n+(j<8?model.l2*w[j]:0))
      }
      for(let j=0;j<8;j++) assert(Math.abs(w[j]-model.coef_[8+j])<1e-5)
      assert(Math.abs(w[8]-model.intercept_[1])<1e-5)
    }
  }
  const X=[[1,1],[2,2.001],[3,3],[4,4.001],[5,5]]
  const ols=await new LinearRegression({backend:'cpu'}).fit(X,[2,4,6,8,10])
  assert(Math.abs(ols.coef_[0]-2)<1e-5 && Math.abs(ols.coef_[1])<1e-5)
  await rejects(()=>ols.fit([[1,1],[2,2],[3,3]],[1,2,3]))
  for(const backend of ['cpu','gpu']) {
    const nb=await new GaussianNB({backend}).fit([[1],[2],[7],[8]],['a','a','b','b'])
    const [a,b]=await Promise.all([nb.predict([[1],[8],[7]]),nb.predict([[8]])])
    assert(a.join('')==='abb' && b[0]==='b')
    const tree=new GradientBoostingRegressor({backend,nEstimators:3})
    await tree.fit(X,[1,2,3,4,5])
    const before=await tree.predict(X)
    await tree.fit(X,[5,4,3,2,1])
    const after=await tree.predict(X)
    assert(before[0]<before[4] && after[0]>after[4])
    await rejects(()=>tree.predict(new Float32Array([1,Infinity])))
    const bad=new Float32Array(18000)
    bad[bad.length-1]=NaN
    await rejects(()=>tree.predict(bad))
  }
}

export async function testNumerics(){
  await localSolvers()
  for(const backend of ['cpu','gpu']) {
    for(const T of [PCA,StandardScaler]) {
      for(const k of [1,2,3]) {
        const model=await new T({backend,nFeatures:4,nComponents:k}).fit(
          [[1,2,3,4],[5,7,8,9],[9,4,8,1],[10,3,7,4],[1,7,2,5]])
        const width=T===PCA?k:4
        const a=Float32Array.from({length:4*257},(_,i)=>i%13)
        const input=a.slice()
        const before=await model.transform(a)
        const first=before[0][0]
        const [one,tail,copy]=await Promise.all([
          model.transform(a.subarray(0,4)),model.transform(a.subarray(4)),model.transform(a)])
        assert(Array.isArray(copy) && copy.length===257 && tail.length===256)
        assert(copy[0].buffer!==before[0].buffer && one[0].buffer!==copy[0].buffer)
        for(let i=0;i<257;i++) {
          assert(copy[i] instanceof Float32Array && copy[i].length===width)
          assert(copy[i].byteOffset===i*width*4 && copy[i].buffer===copy[0].buffer)
          for(let j=0;j<width;j++) assert(copy[i][j]===before[i][j] &&
              copy[i][j]===(i?tail[i-1][j]:one[0][j]))
        }
        copy[0][0]=NaN
        assert(before[0][0]===first && a.every((v,i)=>input[i]===v))
        const dest=model.createOutput(257)
        const bad=a.slice()
        bad[3]=NaN
        const active=model.transformInto(a,dest)
        const results=await Promise.all([active,rejects(()=>model.transformInto(a,dest)),
          rejects(()=>model.transform(bad)),model.transformFlat(a)])
        assert(results[0]===dest)
        for(let i=0;i<a.length/4;i++) for(let j=0;j<width;j++)
          assert(dest[i][j]===before[i][j] && dest[i][j]===results[3][i*width+j])
        await rejects(()=>model.transformInto(bad,dest))
        assert(dest[0][0]===first)
        await rejects(()=>model.transformInto(a,model.createOutput(256)))
        await rejects(()=>model.transformInto(a,before))
        if(width===4) await rejects(()=>model.transformInto(new Float32Array(dest[0].buffer),dest))
        a.fill(1)
        const changed=await model.transform(a)
        await model.transformInto(a,dest)
        assert(dest.every((row,i)=>row.every((v,j)=>v===changed[i][j])))
        assert(changed.some((row,i)=>row.some((v,j)=>v!==before[i][j])))
      }
    }
  }
  // Coalescing must preserve per-request validation and model parameters.
  const data=Float32Array.from({length:64*4},(_,i)=>Math.cos(0.04*i*i))
  const y=Float32Array.from({length:64},(_,i)=>data[4*i]-data[4*i+1])
  for(const T of [LinearRegression,RandomForestRegressor]) {
    const a=await new T({backend:'gpu',nFeatures:4,nEstimators:4}).fit(data,y)
    const b=await new T({backend:'gpu',nFeatures:4,nEstimators:4}).fit(data,y.map(v=>v+2))
    const slice=data.subarray(12,104)
    const expected=await a.predict(data)
    const other=await b.predict(slice)
    const bad=slice.slice()
    bad[0]=Infinity
    const [first,second,third]=await Promise.all([a.predict(data),a.predict(slice),
      b.predict(slice),rejects(()=>a.predict(bad))])
    assert(first.every((v,i)=>v===expected[i]) && second.every((v,i)=>v===expected[i+3]) &&
      third.every((v,i)=>v===other[i]))
  }
  for(const k of [1,2,5,8,9]) {
    const x=Float32Array.from({length:513},(_,i)=>i%83)
    const y=Float32Array.from(x,(_,i)=>i)
    const outputs=[]
    for(const backend of ['cpu','gpu']) {
      const model=await new KNeighborsRegressor({backend,nFeatures:1,nNeighbors:k}).fit(x,y)
      outputs.push(await model.predict(Float32Array.of(0,1.5,3,23.5,55,82)))
    }
    assert(outputs[0].every((v,i)=>v===outputs[1][i]))
  }
  // Exercise tails in the single-dispatch training shader and its cutoffs.
  for(const [n,d] of [[15,3],[1025,7],[2048,30],[2049,4],[1024,31]]) {
    const x=Float32Array.from({length:n*d},(_,i)=>Math.sin(i*i/111))
    const y=Float32Array.from({length:n},(_,i)=>Number(x[i*d]>0))
    for(const T of [LogisticRegression,LinearSVC]) {
      const model=await new T({backend:'gpu',nFeatures:d,maxIter:4}).fit(x,y)
      assert(model.coef_.every(Number.isFinite) && model.coef_.some(v=>v!==0))
      const w=model.coef_.slice()
      await model.fit(x,y)
      assert(w.every((v,i)=>model.coef_[i]===v))
    }
  }
  // Reuse a pipeline and equal-size pooled buffers with different weights.
  const s1=await new StandardScaler({backend:'gpu'}).fit([[0,0,0,0],[2,2,2,2]])
  const s2=await new StandardScaler({backend:'gpu'}).fit([[2,2,2,2],[4,4,4,4]])
  const q4=Float32Array.of(1,1,1,1)
  const jobs=Array.from({length:67},()=>s1.transform(q4))
  jobs.push(s2.transform(q4))
  const outputs=await Promise.all(jobs)
  assert(outputs.slice(0,67).every(out=>out[0][0]===0) && outputs[67][0][0]===-2)
  for(const s of [s1,s2,s1,s2]) assert((await s.transform(q4))[0][0]===(s===s1?0:-2))
  for(const d of [3,4,7,12,16,19]){
    const n=4099
    const x=new Float32Array(n*d+7).subarray(7)
    for(let i=0;i<n;i++) for(let j=0;j<d;j++) x[i*d+j]=1e4+Math.sin(i*(j+1)*0.1)*(j+1)
    const {mean,cov}=await moments(x,d)
    for(let j=0;j<d;j++) {
      let s=0
      for(let i=0;i<n;i++) s+=x[i*d+j]
      assert(Math.abs(s/n-mean[j])<1e-9)
      for(let k=0;k<=j;k++){
        let v=0
        for(let i=0;i<n;i++) v+=(x[i*d+j]-mean[j])*(x[i*d+k]-mean[k])
        assert(Math.abs(cov[j*d+k]-v)<1e-7*Math.max(1,Math.abs(v)))
      }
    }
    for(const backend of ['cpu','gpu']) {
      const q=x.subarray(0,31*d)
      for(const T of [PCA,StandardScaler]){
        const model=await new T({nFeatures:d,backend}).fit(x)
        const [flat,rows]=await Promise.all([model.transformFlat(q),model.transform(q)])
        const width=T===PCA?2:d
        assert(flat.length===31*width && rows.length===31)
        for(let i=0;i<flat.length;i++) assert(rows[Math.floor(i/width)][i%width]===flat[i])
        if(T===PCA) {
          for(let i=0;i<31;i++) for(let c=0;c<2;c++){
            let dot=0
            for(let j=0;j<d;j++) dot+=(q[i*d+j]-mean[j])*model.components_[c*d+j]
            assert(Math.abs(dot-flat[i*2+c])<(backend==='cpu'?1e-5:0.003))
          }
        }
        const bad=q.slice()
        bad[bad.length-1]=NaN
        await rejects(()=>model.transform(bad))
        await rejects(()=>model.transformFlat(bad))
        await rejects(()=>model.fit(bad))
      }
    }
  }
  for(const backend of ['cpu','gpu']){
    const opt={backend,nFeatures:2,maxIter:3}
    const x=new Float32Array([0,0,0,1,1,0,1,1,2,1])
    const y=[0,0,1,1,1]
    const invalid=x.slice()
    invalid[0]=Infinity
    await rejects(()=>new KNeighborsRegressor(opt).fit(invalid,y))
    for(const C of [LinearRegression,LogisticRegression]){
      const m=await new C(opt).fit(x,y)
      await rejects(()=>m.predict(invalid))
    }
  }
}
