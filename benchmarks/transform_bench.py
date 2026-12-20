"""Measure repeated default transforms, eager views and full row consumption."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from harness import session

results = []
with session() as (page, handler):
    for n,m,d in [(1024,512,8),(65536,16384,16)]:
        rng = np.random.default_rng(301)
        data = rng.standard_normal((n+m,d),dtype=np.float32)
        data[:,4] *= 3
        data[:,5] *= 2
        X, Q = data[:n], data[n:]
        handler.batch = data.tobytes()
        repeats = 20 if n==1024 else 3
        for estimator in (PCA(n_components=2),StandardScaler()):
            name = type(estimator).__name__
            estimator.fit(X)
            times = []
            for _ in range(14):
                start = perf_counter()
                for _ in range(repeats):
                    ref = estimator.transform(Q)
                times.append(1000*(perf_counter()-start)/repeats)
            row = dict(model=name, training=n, queries=m, features=d, repeats=repeats,
                       sklearn=median(times[3:]))
            for backend in ('cpu','gpu','auto'):
                ms = page.evaluate("""async ([n,m,d,name,backend,repeats])=>{
                  const ml=await import('./index.mjs')
                  const a=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                  const X=a.subarray(0,n*d),Q=a.subarray(n*d)
                  const model=await new ml[name]({backend,nFeatures:d}).fit(X)
                  const times=[]
                  let out,prev
                  for(let r=0;r<14;r++){
                    const start=performance.now()
                    for(let j=0;j<repeats;j++)out=await model.transform(Q)
                    const dt=(performance.now()-start)/repeats
                    if(r>=3)times.push(dt)
                    if((backend==='auto'?!model.predictBackend_:model.backend_!==backend) || !Array.isArray(out) || out.length!==m ||
                       !(out[0] instanceof Float32Array) || out[0].buffer===prev?.[0].buffer)
                      throw Error('Invalid backend or row ownership')
                    prev=out
                  }
                  const flat=await model.transformFlat(Q)
                  for(let i=0;i<m;i++){
                    if(!(out[i] instanceof Float32Array))throw Error('Missing typed row')
                    for(let j=0;j<out[i].length;j++)
                      if(out[i][j]!==flat[i*out[i].length+j])throw Error('Output mismatch')
                  }
                  window.lastOutput=out
                  return times.sort((a,b)=>a-b)[5]
                }""",[n,m,d,name,backend,repeats])
                values=np.asarray(page.evaluate('()=>lastOutput.map(r=>Array.from(r))'))
                assert values.shape==ref.shape and np.isfinite(values).all()
                if name=='PCA':
                    values *= np.where((values*ref).sum(axis=0)<0,-1,1)
                error=float(np.abs(values-ref).max())
                assert error < 1e-5
                row[backend]=ms
                row[backend+'_error']=error
            # Charge first access to every typed row to a separate timer.
            # This is additional work beyond returning a completed transform.
            row.update(page.evaluate("""async ([n,m,d,name,repeats])=>{
              const ml=await import('./index.mjs')
              const a=new Float32Array(await (await fetch('/batch')).arrayBuffer())
              const X=a.subarray(0,n*d),Q=a.subarray(n*d)
              const model=await new ml[name]({backend:'auto',nFeatures:d}).fit(X)
              const reference=await model.transformFlat(Q)
              const results={}
              for(const mode of ['eager','default_read','eager_read']){
                const times=[]
                let sum=0,rows
                for(let r=0;r<14;r++){
                  const t=performance.now()
                  for(let j=0;j<repeats;j++){
                    rows=mode==='default_read'?await model.transform(Q):
                      await model.transform(Q,{output:'eager'})
                    if(mode!=='eager') for(let i=0;i<m;i++){
                      const view=rows[i]
                      for(let h=0;h<view.length;h++) sum+=view[h]
                    }
                  }
                  if(r>=3) times.push((performance.now()-t)/repeats)
                }
                if(!Number.isFinite(sum)) throw Error('Non-finite checksum')
                for(let i=0;i<m;i++){
                  const view=rows[i]
                  for(let h=0;h<view.length;h++)
                    if(view[h]!==reference[i*view.length+h]) throw Error('Unexpected transform value')
                }
                results[mode]=times.sort((a,b)=>a-b)[5]
              }
              return results
            }""",[n,m,d,name,repeats]))
            print(row)
            results.append(row)
(Path(__file__).resolve().parents[1] / 'ml' / 'transform-results.json').write_text(json.dumps(results,indent=2)+'\n')
