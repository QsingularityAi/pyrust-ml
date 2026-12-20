import * as ml from './index.mjs'
import {selectBackend} from './auto.mjs'
import {nativeAvailable} from './native.mjs'

function check(ok,message) { if(!ok) throw Error('Auto backend: '+message) }
async function reject(call) {
  try {await call()} catch {return}
  throw Error('Expected invalid input to be rejected')
}

export async function testAuto() {
  const native=nativeAvailable(), gpu=!!globalThis.navigator?.gpu
  const host=native?'native':'cpu'
  const web={native:false,gpu:true,parallel:true}
  const pick=(name,phase,n,d,model={},cap=web)=>selectBackend(name,phase,n,d,model,cap)
  check(pick('LinearSVC','fit',1024,8,{maxIter:100})==='cpu','small CPU')
  check(pick('LinearSVC','fit',65536,16,{maxIter:100})==='gpu','large GPU')
  check(pick('LinearSVC','predict',65536,16)==='cpu','different phase')
  check(pick('LinearSVC','fit',65536,16,{maxIter:100},{})==='cpu','missing accelerators')
  check(pick('KNeighborsClassifier','predict',8192,8,{k:129,y_:{length:65536}},
    {...web,parallel:false})==='cpu','GPU limits')
  check(pick('PCA','predict',16384,16,{},{native:true})==='native','native projection')
  const X=[[-3,1],[-2,0],[2,0],[3,1]], y=['a','a','b','b']
  const forest=new ml.RandomForestClassifier({nEstimators:16,maxDepth:3})
  check(await forest.fit(X,y)===forest && forest.backend==='auto','default policy and fit identity')
  check(forest.fitBackend_==='cpu','small tree training')
  const small=await forest.predict(X)
  check(small.join()===y.join() && forest.predictBackend_===host,'small forest prediction')
  const many=Array.from({length:12000},(_,i)=>X[i%4])
  const large=await forest.predict(many)
  check(large.every((v,i)=>v===y[i%4]),'large forest predictions')
  check(forest.predictBackend_===(gpu&&!native?'gpu':host),'prediction size routing')
  const [a,b]=await Promise.all([forest.predict(many),forest.predict(X)])
  check(a.join()===large.join() && b.join()===small.join(),'concurrent backend isolation')
  await reject(()=>forest.fit(X,[1]))
  check((await forest.predict(X)).join()===small.join(),'failed fit left original intact')
  await forest.fit(X,y.slice().reverse())
  check(forest.predictBackend_===undefined && (await forest.predict(X)).join()===y.slice().reverse().join(),'refit')
  const fixed=new ml.RandomForestClassifier({backend:'cpu',nEstimators:16})
  await fixed.fit(X,y)
  await fixed.predict(many)
  check(fixed.backend_==='cpu','explicit CPU override')
  const km=await new ml.KMeans({nClusters:2,backend:'auto'}).fit(X)
  check((await km.prepare(X).predict()).join()===(await km.predict(X)).join(),'snapshot')
  const scaler=await new ml.StandardScaler().fit(X)
  const values=await scaler.transform(X,{output:'matrix'})
  const pca=await new ml.PCA({nComponents:1}).fit(values)
  const rows=pca.createOutput(4)
  await pca.transformInto(values,rows)
  check(rows[0][0]===(await pca.transformFlat(values))[0] && pca.predictBackend_===host,'matrix and destination')
  const pipe=new ml.Pipeline([new ml.StandardScaler(),new ml.LogisticRegression()])
  await pipe.fit(X,y)
  check((await pipe.predict(X)).join()===y.join(),'pipeline')
  const logistic=await new ml.LogisticRegression().fit(X,y)
  check((await logistic.predictProba(X)).length===4 && logistic.predictBackend_===host,'probability route')
  const clustered=await new ml.DBSCAN({minSamples:2,eps:1}).fitPredict([[1],[2],[10]])
  check(clustered.join()==='0,0,-1','fitPredict')
  if(native) {
    const shared=new Float32Array(new SharedArrayBuffer(8))
    check((await scaler.transform(shared)).length===1 && scaler.backend_==='cpu','shared memory fallback')
  }
  if(gpu) {
    // An actual dispatch followed by an out-of-sample CPU query.
    const x=Float32Array.from({length:8192*16},(_,i)=>Math.sin(i/5))
    const labels=Uint32Array.from({length:8192},(_,i)=>i%2)
    const svc=await new ml.LinearSVC({nFeatures:16,maxIter:12}).fit(x,labels)
    await svc.predict(x.subarray(0,16))
    check(svc.fitBackend_==='gpu' && svc.predictBackend_==='cpu','fit/query routing')
  }
  await testDefaultRows()
  console.log('Automatic selection checks passed',host,gpu?'WebGPU':'no WebGPU')
}

async function testDefaultRows() {
  const d=16, n=4097
  for(const T of [ml.PCA,ml.StandardScaler]) {
    const X=Float32Array.from({length:8192*d},(_,i)=>Math.sin(i*i/193))
    const Q=X.slice(0,n*d)
    const fit=()=>new T({nFeatures:d}).fit(X)
    const before=await (await fit()).transform(Q)
    X[0]+=10
    const model=await fit()
    const other=Q.slice()
    other[0]+=2
    const [a,b]=await Promise.all([model.transform(Q),model.transform(other)])
    const width=a[0].length
    check(new Set([a,b,before].map(rows=>rows[0].buffer)).size===3,'one-shot output buffer')
    for(const [rows,input] of [[a,Q],[b,other]]) {
      const flat=await model.transformFlat(input)
      check(Array.isArray(rows) && rows.length===n,'default output type')
      for(let i=0;i<n;i++) {
        const row=rows[i]
        check(row instanceof Float32Array && row.buffer===rows[0].buffer &&
          row.byteOffset===i*width*4 && row.length===width,'default row layout')
        for(let j=0;j<width;j++) check(row[j]===flat[i*width+j],'default value')
      }
    }
    const changed=await fit()
    check((await changed.transform(Q.subarray(d))).length===n-1,'changed batch size')
    await changed.transform(Q)
    const bad=Q.slice()
    bad[bad.length-1]=Infinity
    const retry=await fit()
    await reject(()=>retry.transform(bad))
    const fresh=await retry.transform(Q)
    a[0][0]=NaN
    check(Number.isFinite(fresh[0][0]) && Number.isFinite(before[0][0]),'retained rows')
  }
}
