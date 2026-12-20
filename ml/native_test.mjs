import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import * as ml from './index.mjs'
import {native} from './native.mjs'
import {test} from './test.mjs'

// The reference CPU backend normally fetches its module over HTTP.
globalThis.fetch=async url=>{
  assert.equal(url.href,new URL('./nearest.wasm',import.meta.url).href)
  return new Response(readFileSync(url))
}
await test('native')
const names=['LinearRegression','LogisticRegression','LinearSVC','DecisionTreeClassifier',
  'DecisionTreeRegressor','RandomForestClassifier','RandomForestRegressor',
  'GradientBoostingClassifier','GradientBoostingRegressor','KNeighborsClassifier',
  'KNeighborsRegressor','GaussianNB','DBSCAN','AgglomerativeClustering',
  'StandardScaler','PCA','NearestCentroid','KMeans']
for(const d of [7,8,16]) {
  const n=641,m=57
  const a=Float32Array.from({length:(n+m)*d+3},(_,i)=>Math.sin(0.01*i*i)+Math.cos(i/4)).subarray(3)
  const x=a.subarray(0,n*d),q=a.subarray(n*d)
  const target=Float32Array.from({length:n},(_,i)=>2*x[i*d]-x[i*d+1]+x[i*d+2])
  const labels=target.map(v=>Number(v>0))
  for(const name of names) {
    const outputs=[]
    for(const backend of ['cpu','native']) {
      const opts={backend,nFeatures:d,nEstimators:4,nClusters:4,maxDepth:5,maxIter:20}
      const model=await new ml[name](opts).fit(x,name.endsWith('Regressor')||name==='LinearRegression'?target:labels)
      const out=model.predict?await model.predict(q):model.transform?await model.transformFlat(q):model.labels_
      assert.equal(model.backend_,backend)
      if(model.transform) {
        const dest=model.createOutput(m)
        assert.equal(await model.transformInto(q,dest),dest)
        assert.deepEqual(new Float32Array(dest[0].buffer),out)
      }
      outputs.push(Array.from(out))
      const bad=x.slice()
      bad[bad.length-1]=NaN
      if(model.predict) await assert.rejects(model.predict(bad))
      if(model.transform) await assert.rejects(model.transform(bad))
      await assert.rejects(model.fit(bad,labels))
    }
    assert.equal(outputs[0].length,outputs[1].length)
    for(let i=0;i<outputs[0].length;i++)
      assert.ok(Math.abs(outputs[0][i]-outputs[1][i])<1e-5,name+' d='+d+' index='+i)
  }
  console.log(names.length,'native/Wasm comparisons passed at width',d)
}
const opts={backend:'native'}
const rows=[[-4,1],[-3,0],[0,5],[0,4],[3,1],[5,0]]
const y=['a','a','b','b','c','c']
for(const T of [ml.LinearSVC,ml.LogisticRegression,ml.DecisionTreeClassifier,ml.GaussianNB]) {
  const model=await new T(opts).fit(rows,y)
  assert.deepEqual(await model.predict(rows),y)
}
const pipe=new ml.Pipeline([new ml.StandardScaler(opts),new ml.PCA(opts),new ml.LogisticRegression(opts)])
await pipe.fit(rows,y)
assert.deepEqual(await pipe.predict(rows),y)
const x=Float32Array.of(1,2)
assert.throws(()=>native('update',x,1,Uint32Array.of(0,2),1,0,x),RangeError)
assert.throws(()=>native('traverse',x,1,Float64Array.of(1,0,0,1,1),1),RangeError)
assert.throws(()=>native('scores',x,2,x,3),RangeError)
assert.throws(()=>native('copy',new Float32Array(new SharedArrayBuffer(8)),1),RangeError)
assert.throws(()=>native('copy',x,3),RangeError)
console.log('Native pipeline, multiclass and boundary checks passed')

await (await import('./matrix_test.mjs')).testMatrix('native')
console.log('Native dense matrices passed')
await (await import('./auto_test.mjs')).testAuto()

// Compare each NEON block and the scalar remainder to an independent
// score calculation, including odd widths, offsets and exact ties.
for(const d of [1,3,7,8,16,31]) {
  const n=67
  const x=Float32Array.from({length:n*d+1},(_,i)=>Math.sin(i*i/37)).subarray(1)
  const p=Float32Array.from({length:2+4*d},(_,i)=>0.7+Math.cos(i)/2)
  const reference=Array.from({length:n},(_,i)=>{
    const scores=[p[0],p[1]]
    for(let c=0;c<2;c++) for(let j=0;j<d;j++) {
      const h=2+c*d+j,delta=x[i*d+j]-p[h]
      scores[c]-=delta*delta*p[h+2*d]
    }
    return Number(scores[1]>scores[0])
  })
  for(const rows of [1,2,3,4,5,66,67]) {
    const ids=native('bayes',x.subarray(0,rows*d),d,p,2)
    assert.deepEqual(Array.from(ids),reference.slice(0,rows))
  }
  assert.ok(native('bayes',x,d,p.fill(1),2).every(id=>id===0))
  assert.throws(()=>native('bayes',x,d,p.subarray(1),2),RangeError)
}
console.log('GaussianNB SIMD, ties and scalar tails passed')
