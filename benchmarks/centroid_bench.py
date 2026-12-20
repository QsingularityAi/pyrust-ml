"""Matched held-out KMeans and NearestCentroid fit/predict comparison."""
from statistics import median
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestCentroid
from harness import session
from native_reference import run_native

rng=np.random.default_rng(522)
results=[]
with session() as (page,handler):
    for n,m,d,k in [(1024,512,8,4),(65536,16384,32,16)]:
        centers=rng.standard_normal((k,d),dtype=np.float32)*3
        y=rng.integers(k,size=n+m)
        x=centers[y]+rng.standard_normal((n+m,d),dtype=np.float32)
        X,Q=x[:n],x[n:]
        init=centers+rng.standard_normal((k,d),dtype=np.float32)
        for estimator,opts in [(KMeans(n_clusters=k,n_init=1,max_iter=30,tol=0,init=init),
                                dict(nClusters=k,init=init.ravel().tolist(),maxIter=30)),
                               (NearestCentroid(),{})]:
            name=type(estimator).__name__
            labels=y[:n].astype(np.float32)
            times=[]
            for _ in range(4):
                start=perf_counter()
                estimator.fit(X,labels)
                mid=perf_counter()
                ref=estimator.predict(Q)
                end=perf_counter()
                times.append(((mid-start)*1000,(end-mid)*1000))
            row=dict(name=name,n=n,m=m,d=d,sklearn=[*map(median,zip(*times[1:])),1.0])
            handler.batch=x.tobytes()+labels.tobytes()
            for backend in ('cpu','gpu','native','auto','node_auto'):
                key='browser_auto' if backend=='auto' else backend
                if backend=='node_auto':
                    fit,predict,out,route=run_native(handler.batch,name,n,m,d,opts,backend='auto')
                elif backend=='native':
                    fit,predict,out=run_native(handler.batch,name,n,m,d,opts)
                else:
                    fit,predict,out,route=page.evaluate("""async ([name,n,m,d,opts,backend])=>{
                      const ML=await import('./index.mjs')
                      const a=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                      const X=a.subarray(0,n*d),Q=a.subarray(n*d,(n+m)*d),y=a.subarray((n+m)*d)
                      if(opts.init) opts.init=new Float32Array(opts.init)
                      const fit=[],pred=[]
                      let out,route
                      for(let i=0;i<4;i++){
                        const model=new ML[name]({...opts,nFeatures:d,backend})
                        const start=performance.now()
                        await model.fit(X,y)
                        const mid=performance.now()
                        out=await model.predict(Q)
                        const end=performance.now()
                        if(backend==='auto') route=[model.fitBackend_,model.predictBackend_]
                        else if(model.backend_!==backend) throw Error(name)
                        if(i){fit.push(mid-start);pred.push(end-mid)}
                      }
                      const med=a=>a.sort((a,b)=>a-b)[1]
                      return [med(fit),med(pred),Array.from(out),route]
                    }""",[name,n,m,d,opts,backend])
                np.testing.assert_array_equal(ref,out)
                if key.endswith('_auto'):
                    assert all(route)
                    row[key+'_route']=route
                row[key]=[fit,predict,float(np.mean(ref==out))]
            print(row)
            results.append(row)
(Path(__file__).resolve().parents[1] / 'ml' / 'centroid-results.json').write_text(json.dumps(results,indent=2)+'\n')
