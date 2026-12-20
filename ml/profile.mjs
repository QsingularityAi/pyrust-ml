// Browser-only microbenchmarks. Import from the playground console.
// This independent workload does not use any saved predictions or Python.
import * as ml from './index.mjs'

export async function profile({backend='cpu',rows=65536,features=16,rounds=3}={}) {
  if(!Number.isSafeInteger(rows)||rows<256||!Number.isSafeInteger(features)||features<4||
      !Number.isSafeInteger(rounds)||rounds<1) throw new RangeError('Invalid profile dimensions')
  let seed=21
  function random(){
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return seed/4294967296
  }
  const x=Float32Array.from({length:rows*features},()=>random()*2-1)
  const target=Float32Array.from({length:rows},(_,i)=>2*x[i*features]+x[i*features+1]-x[i*features+2])
  const labels=target.map(v=>Number(v>0))
  const output=[]
  const median=a=>a.sort((u,v)=>u-v)[Math.floor(a.length/2)]
  for(const name of ['LinearRegression','LogisticRegression','LinearSVC','DecisionTreeClassifier',
      'DecisionTreeRegressor','RandomForestClassifier','RandomForestRegressor',
      'GradientBoostingClassifier','GradientBoostingRegressor','GaussianNB','KNeighborsClassifier',
      'KNeighborsRegressor','PCA','StandardScaler','DBSCAN','AgglomerativeClustering',
      'NearestCentroid','KMeans']) {
    const clustering=['AgglomerativeClustering','DBSCAN'].includes(name)
    const neighbors=name.startsWith('KNeighbors')
    const n=Math.min(Math.floor(rows*0.8),clustering?8192:neighbors?16384:rows)
    const m=clustering?0:Math.min(rows-n,neighbors?2048:16384)
    const X=x.subarray(0,n*features),Q=x.subarray(n*features,(n+m)*features)
    const y=(name.endsWith('Regressor')||name==='LinearRegression'?target:labels).subarray(0,n)
    const fit=[],predict=[]
    for(let i=0;i<=rounds;i++) {
      const model=new ml[name]({backend,nFeatures:features,nEstimators:15,nClusters:16,maxIter:30})
      const a=performance.now()
      await model.fit(X,y)
      const b=performance.now()
      const result=clustering?model.labels_:model.transform?await model.transform(Q):await model.predict(Q)
      const c=performance.now()
      if(result.length!==(m||n)) throw Error(name)
      if(i){fit.push(b-a);predict.push(c-b)}
    }
    output.push({name,backend,n,m,fitMs:median(fit),predictMs:m?median(predict):null})
  }
  return output
}

// These controls measure two individual costs. They overlap during execution,
// so neither their sum nor their difference is a transform time.
export async function profileTransformCosts() {
  const {run}=await import('./gpu.mjs')
  const x=Float32Array.of(1),p=Float32Array.of(2)
  const times=[],rows=[]
  let views
  for(let r=0;r<14;r++) {
    const start=performance.now()
    for(let j=0;j<20;j++) {
      const result=await run(x,p,1,'out[0]=x[0]+p[0];')
      if(result[0]!==3) throw Error('GPU control failed')
    }
    if(r>=3) times.push((performance.now()-start)/20)
  }
  for(const width of [2,16]) {
    const buffer=new ArrayBuffer(16384*width*4)
    const samples=[]
    for(let r=0;r<14;r++) {
      const start=performance.now()
      for(let rep=0;rep<3;rep++) {
        views=new Array(16384)
        for(let j=0;j<views.length;j++)
          views[j]=new Float32Array(buffer,j*width*4,width)
      }
      if(r>=3) samples.push((performance.now()-start)/3)
      if(views[16383].length!==width) throw Error('Row control failed')
    }
    rows.push(samples.sort((a,b)=>a-b)[5])
  }
  return {singleFloatGPUms:times.sort((a,b)=>a-b)[5],pcaRowViewsMs:rows[0],scalerRowViewsMs:rows[1]}
}
