"""Large-data comparison. Python is a reference harness only."""
import json
import sys
from native_reference import run_native
small = '--small' in sys.argv
include_native = '--native' in sys.argv
filename = 'small-results.json' if small else 'large-results.json'
from statistics import median
from time import perf_counter
from pathlib import Path
import numpy as np
import sklearn
from sklearn import linear_model, tree, ensemble, neighbors, naive_bayes, svm, cluster, decomposition, preprocessing
from sklearn.metrics import accuracy_score, r2_score, adjusted_rand_score
from harness import session

rng=np.random.default_rng(301)
x=rng.standard_normal((1536,8) if small else (81920,16),dtype=np.float32)
x[:,4]*=3
x[:,5]*=2
target=2*x[:,0]-x[:,1]+0.5*x[:,2]+0.1*x[:,3]
y=(target>0).astype(np.float32)
models=[
 (linear_model.LinearRegression(),{},target),
 (linear_model.LogisticRegression(),{},y),
 (svm.LinearSVC(),{},y),
 (tree.DecisionTreeClassifier(max_depth=8,random_state=42),{'maxDepth':8},y),
 (tree.DecisionTreeRegressor(max_depth=8,random_state=42),{'maxDepth':8},target),
 (ensemble.RandomForestClassifier(n_estimators=15,max_depth=8,random_state=42),{'maxDepth':8,'nEstimators':15},y),
 (ensemble.RandomForestRegressor(n_estimators=15,max_depth=8,random_state=42),{'maxDepth':8,'nEstimators':15},target),
 (ensemble.GradientBoostingClassifier(n_estimators=20,random_state=42),{'nEstimators':20},y),
 (ensemble.GradientBoostingRegressor(n_estimators=20,random_state=42),{'nEstimators':20},target),
 (neighbors.KNeighborsClassifier(),{},y),
 (neighbors.KNeighborsRegressor(),{},target),
 (naive_bayes.GaussianNB(),{},y),
 (preprocessing.StandardScaler(),{},None),
 (decomposition.PCA(n_components=2),{},None),
 (cluster.DBSCAN(eps=0.45),{'eps':0.45},None),
 (cluster.AgglomerativeClustering(n_clusters=8,linkage='single'),{'nClusters':8},None)
]
results=[]
print('scikit-learn',sklearn.__version__)
with session() as (page,handler):
    for model,opts,labels in models:
        name=type(model).__name__
        n,m=(16384,2048) if name.startswith('KNeighbors') else (65536,16384)
        if small: n,m=1024,512
        a=x[:n]
        if name in ('DBSCAN','AgglomerativeClustering'):
            n,m=(512 if small else 8192),0
            a=rng.standard_normal((n,6),dtype=np.float32)*0.18
            a+=np.repeat(np.arange(8),n//8)[:,None]*3
        q=x[n:n+m]
        d=a.shape[1]
        train=None if labels is None else labels[:n]
        fit,pred=[],[]
        for _ in range(4):
            start=perf_counter()
            model.fit(a,train)
            mid=perf_counter()
            out=(model.transform(q) if hasattr(model,'transform') else model.predict(q)) if m else model.labels_
            stop=perf_counter()
            fit.append(1000*(mid-start))
            pred.append(1000*(stop-mid))
        def quality(v):
            if not m: return adjusted_rand_score(out,v)
            if labels is y: return accuracy_score(labels[n:n+m],v)
            if labels is target: return r2_score(labels[n:n+m],v)
            if name=='PCA': v=v*np.sign(np.sum(v*out,axis=0))
            return float(np.abs(out-v).max())
        result=dict(name=name,n=n,m=m,d=d,sklearn=[median(fit[1:]),median(pred[1:]) if m else None,quality(out)])
        handler.batch=a.tobytes()+q.tobytes()+(train.tobytes() if train is not None else b'')
        for backend in ['cpu','gpu','auto']:
            key='browser_auto' if backend=='auto' else backend
            ft,pt,route=page.evaluate("""async ([name,n,m,d,opts,backend])=>{
              const ML=await import('./index.mjs')
              const data=new Float32Array(await (await fetch('/batch')).arrayBuffer())
              const X=data.subarray(0,n*d),Q=data.subarray(n*d,(n+m)*d),y=data.subarray((n+m)*d)
              const fit=[],pred=[];let route
              for(let i=0;i<4;i++){
                const model=new ML[name]({...opts,nFeatures:d,backend})
                const start=performance.now()
                await model.fit(X,y)
                const mid=performance.now()
                const out=m?(model.transform?await model.transform(Q):await model.predict(Q)):model.labels_
                const stop=performance.now()
                if(model.transform && (!Array.isArray(out) || !(out[0] instanceof Float32Array) ||
                    out[0].buffer===window.lastOutput?.[0]?.buffer)) throw Error('Expected fresh typed rows')
                if(backend==='auto') route=[model.fitBackend_,model.predictBackend_]
                if((backend!=='auto'&&model.backend_!==backend)||out.length!==(m||n)) throw Error(name)
                if(i){fit.push(mid-start);pred.push(stop-mid)}
                window.lastOutput=out
              }
              const med=a=>a.sort((a,b)=>a-b)[1]
              return [med(fit),m?med(pred):null,route]
            }""",[name,n,m,d,opts,backend])
            js=page.evaluate("()=>Array.from(lastOutput,v=>ArrayBuffer.isView(v)?Array.from(v):v)")
            v=np.asarray(js,dtype=float)
            assert v.shape==out.shape and np.isfinite(v).all()
            score=quality(v)
            result[key]=[ft,pt,score]
            if backend=='auto':
                assert route[0] and (not m or route[1])
                result[key+'_route']=route
            assert (score<0.002 if labels is None and m else score>0.6),(name,backend,score)
            if hasattr(model,'transform'):
                # Additional dense result timing. Preserve the original row API above.
                flat=page.evaluate("""async ([name,n,m,d,opts,backend])=>{
                  const ML=await import('./index.mjs')
                  const data=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                  const X=data.subarray(0,n*d),Q=data.subarray(n*d,(n+m)*d)
                  const model=new ML[name]({...opts,nFeatures:d,backend})
                  await model.fit(X)
                  const samples=[]
                  const width=lastOutput[0].length
                  for(let i=0;i<4;i++) {
                    const start=performance.now()
                    const values=await model.transformFlat(Q)
                    const stop=performance.now()
                    if(i) samples.push(stop-start)
                    if(values.length!==m*width) throw Error('Invalid flat shape')
                    for(let r=0;r<m;r++) for(let j=0;j<width;j++)
                      if(values[r*width+j]!==lastOutput[r][j]) throw Error('Flat/row discrepancy')
                  }
                  return samples.sort((a,b)=>a-b)[1]
                }""",[name,n,m,d,opts,backend])
                result[key+'_flat_ms']=flat
                print(name,backend,'flat ms',flat)
                matrix_ms=page.evaluate('''async ([name,n,m,d,opts,backend])=>{
                  const ML=await import('./index.mjs')
                  const data=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                  const X=data.subarray(0,n*d),Q=data.subarray(n*d,(n+m)*d)
                  const times=[]
                  let last
                  for(let i=0;i<4;i++) {
                    const model=await new ML[name]({...opts,nFeatures:d,backend}).fit(X)
                    const start=performance.now()
                    const result=await model.transform(Q,{output:'matrix'})
                    const elapsed=performance.now()-start
                    if(i) times.push(elapsed)
                    const width=lastOutput[0].length
                    if(!(result instanceof ML.DenseMatrix)||result.shape[0]!==m||
                        result.shape[1]!==width||result.values.buffer===last?.buffer)
                      throw Error('Matrix ownership or shape mismatch')
                    for(let r=0;r<m;r++) for(let j=0;j<width;j++)
                      if(result.values[r*width+j]!==lastOutput[r][j])throw Error('Matrix value mismatch')
                    last=result.values
                  }
                  return times.sort((a,b)=>a-b)[1]
                }''',[name,n,m,d,opts,backend])
                result[key+'_matrix_ms']=matrix_ms
        if include_native:
            ft,pt,v=run_native(handler.batch,name,n,m,d,opts)
            assert v.shape==out.shape and np.isfinite(v).all()
            score=quality(v)
            result['native']=[ft,pt,score]
            if hasattr(model,'transform'):
                _,matrix_ms,values=run_native(handler.batch,name,n,m,d,opts,matrix=True)
                np.testing.assert_array_equal(values,v)
                result['native_matrix_ms']=matrix_ms
                print(name,'matrix ms',*[result[b+'_matrix_ms'] for b in ('cpu','gpu','native')])
            assert (score<0.002 if labels is None and m else score>0.6),(name,score)
            ft,pt,v,route=run_native(handler.batch,name,n,m,d,opts,backend='auto')
            assert v.shape==out.shape and np.isfinite(v).all()
            score=quality(v)
            result['node_auto']=[ft,pt,score]
            result['node_auto_route']=route
            assert (score<0.002 if labels is None and m else score>0.6),(name,'node_auto',score)
            if hasattr(model,'transform'):
                _,matrix_ms,values,mroute=run_native(handler.batch,name,n,m,d,opts,matrix=True,backend='auto')
                np.testing.assert_array_equal(values,v)
                assert mroute==route
                result['node_auto_matrix_ms']=matrix_ms
        results.append(result)
        print(name,*(key+' '+str([round(t,5) if t is not None else '-' for t in result[key]]) for key in ('sklearn','cpu','gpu','native','browser_auto','node_auto') if key in result))
        (Path(__file__).resolve().parents[1] / 'ml' / filename).write_text(json.dumps(results,indent=2)+'\n')
