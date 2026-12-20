"""Paired Lloyd benchmarks with identical initial centers and input bytes."""
from statistics import median
import sys
from native_reference import run_centers
from time import perf_counter
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from harness import session

rng = np.random.default_rng(71)
print('scikit-learn', sklearn.__version__)
with session() as (page, handler):
    for backend in ['cpu','gpu']:
        page.evaluate("async b => (await import('./test.mjs')).test(b)",backend)
    for n,d,k,scale in [(65536,32,16,3),(65536,64,64,3),(262144,64,64,3),
                        (65536,64,128,3),(65536,64,256,3),(65536,32,16,0.8)]:
        print('center scale',scale)
        centers = rng.standard_normal((k,d),dtype=np.float32)*scale
        x = centers[rng.integers(k,size=n)] + rng.standard_normal((n,d),dtype=np.float32)
        init = centers + rng.standard_normal((k,d),dtype=np.float32)
        model = KMeans(n_clusters=k,init=init,n_init=1,max_iter=30,tol=0,algorithm='lloyd')
        fit, pred = [], []
        for _ in range(7):
            start = perf_counter()
            model.fit(x)
            mid = perf_counter()
            labels = model.predict(x)
            stop = perf_counter()
            fit.append(1000*(mid-start))
            pred.append(1000*(stop-mid))
        print(n,d,k,'sklearn',median(fit[2:]),median(pred[2:]), 'iterations',model.n_iter_)
        handler.batch = init.tobytes()+x.tobytes()+labels.astype(np.float32).tobytes()
        for backend in (['cpu','gpu','native'] if '--native' in sys.argv else ['cpu','gpu']):
            if backend=='native':
                result = run_centers(handler.batch,'kmeans',n,d,k)
            else:
                result = page.evaluate("""async ([n,d,k,backend])=>{
              const {KMeans}=await import('./index.mjs')
              const a=new Float32Array(await (await fetch('/batch')).arrayBuffer())
              const init=a.subarray(0,k*d), x=a.subarray(k*d,-n), ref=a.subarray(-n)
              const model=new KMeans({nFeatures:d,nClusters:k,init,backend,maxIter:30})
              const fit=[], pred=[]
              for(let i=0;i<7;i++){
                const start=performance.now()
                await model.fit(x)
                const mid=performance.now()
                const y=await model.predict(x)
                const end=performance.now()
                if(i>=2){fit.push(mid-start);pred.push(end-mid)}
                if(model.backend_!==backend || y.length!==n || y.some((v,j)=>v!==model.labels_[j]))
                  throw Error('prediction mismatch')
              }
              const med=v=>v.sort((a,b)=>a-b)[2]
              const snapshot=model.prepare(x), reuse=[]
              for(let i=0;i<7;i++){
                const start=performance.now()
                const y=await snapshot.predict()
                if(i>=2) reuse.push(performance.now()-start)
                if(y.some((v,j)=>v!==ref[j])) throw Error('prepared prediction mismatch')
              }
              return [med(fit),med(pred),model.n_iter_,Array.from(model.centers_),med(reuse),model.labels_.filter((v,j)=>v!==ref[j]).length]
            }""",[n,d,k,backend])
            if scale==3:
                np.testing.assert_allclose(result[3],model.cluster_centers_.ravel(),atol=2e-4)
                assert result[5]==0
            else:
                assert result[5]/n<0.01
            print(backend,*result[:3], 'prepared',result[4],'differences',result[5])
