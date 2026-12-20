"""Check native booster formats and large-batch browser inference."""
from pathlib import Path
import sys
from native_reference import run_native
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from export_boost import train
from harness import session

rng=np.random.default_rng(99)
n,m,d=(1024,512,8) if '--small' in sys.argv else (65536,16384,16)
X=rng.standard_normal((n+m,d),dtype=np.float32)
y=X[:,0]+0.25*X[:,1]-X[:,2]
q=X[n:]
with session() as (page,handler), TemporaryDirectory() as tmp:
    for engine in ['xgboost','catboost','lightgbm']:
        for task in ['binary','regression']:
            target=(y>0).astype(int) if task=='binary' else y
            start=perf_counter()
            model,_=train(engine,X[:n],target[:n],task)
            print(engine,task,'reference training+export',round(1000*(perf_counter()-start),3))
            path=Path(tmp)/'model.json'
            if engine=='xgboost':
                model.save_model(path)
            elif engine=='catboost':
                model.save_model(str(path),format='json')
            else:
                model.booster_.save_model(str(path))
            times=[]
            for _ in range(6):
                start=perf_counter()
                pred=model.booster_.predict(q) if engine=='lightgbm' else model.predict(q)
                if task=='binary' and engine=='lightgbm':
                    pred=(pred>0.5).astype(int)
                times.append(1000*(perf_counter()-start))
            print('native',round(median(times[1:]),3))
            handler.batch=q.tobytes()
            for backend in ['cpu','gpu','auto']:
                ms,js,selected=page.evaluate("""async ([engine,raw,task,backend])=>{
                    const {importBooster}=await import('./index.mjs')
                    const model=importBooster(engine,raw,{task,backend})
                    const q=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                    const times=[]
                    let pred
                    for(let i=0;i<6;i++) {
                      const start=performance.now()
                      pred=await model.predict(q)
                      if(i) times.push(performance.now()-start)
                    }
                    return [times.sort((a,b)=>a-b)[2],pred,model.backend_]
                }""",[engine,path.read_text(),task,backend])
                err=np.max(np.abs(pred-js))
                print(backend,round(ms,3),'max error',err,'via',selected)
                np.testing.assert_allclose(pred,js,atol=1e-5,rtol=1e-5)

            if '--native' in sys.argv:
                _,ms,js=run_native(handler.batch,'BoostedModel',0,len(q),q.shape[1],
                                   {'task':task},{'engine':engine,'path':str(path)})
                print('pyrust-native',round(ms,3),'max error',np.max(np.abs(pred-js)))
                np.testing.assert_allclose(pred,js,atol=1e-5,rtol=1e-5)

                _,ms,js,route=run_native(handler.batch,'BoostedModel',0,len(q),q.shape[1],
                                        {'task':task},{'engine':engine,'path':str(path)},backend='auto')
                print('node-auto',round(ms,3),'max error',np.max(np.abs(pred-js)),'via',route[1])
                np.testing.assert_allclose(pred,js,atol=1e-5,rtol=1e-5)
