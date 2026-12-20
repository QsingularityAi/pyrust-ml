"""Browser and Python fit/predict medians in ms, plus held-out quality checks."""
import json
from statistics import median
from time import perf_counter
import numpy as np
from sklearn import linear_model, tree, ensemble, neighbors, naive_bayes, svm, cluster, decomposition
from sklearn.metrics import accuracy_score, r2_score, adjusted_rand_score
from harness import session
from export_boost import train

rng = np.random.default_rng(100)
x = rng.standard_normal((1536,8),dtype=np.float32)
response = x[:,0]*2-x[:,1]+0.5*x[:,2]
classes = (response>0).astype(int)
models = [
    (linear_model.LinearRegression(),{},response),
    (linear_model.LogisticRegression(),{},classes),
    (svm.LinearSVC(),{},classes),
    (tree.DecisionTreeClassifier(max_depth=8,random_state=42),{'maxDepth':8},classes),
    (tree.DecisionTreeRegressor(max_depth=8,random_state=42),{'maxDepth':8},response),
    (ensemble.RandomForestClassifier(n_estimators=15,max_depth=8,random_state=42),{'maxDepth':8,'nEstimators':15},classes),
    (ensemble.RandomForestRegressor(n_estimators=15,max_depth=8,random_state=42),{'maxDepth':8,'nEstimators':15},response),
    (ensemble.GradientBoostingClassifier(n_estimators=20,random_state=42),{'nEstimators':20},classes),
    (ensemble.GradientBoostingRegressor(n_estimators=20,random_state=42),{'nEstimators':20},response),
    (neighbors.KNeighborsClassifier(),{},classes),
    (neighbors.KNeighborsRegressor(),{},response),
    (naive_bayes.GaussianNB(),{},classes)
]


def measure(model, X, y=None, Q=None):
    fit, pred = [], []
    for _ in range(4):
        start = perf_counter()
        model.fit(X,y)
        mid = perf_counter()
        if Q is None:
            out = model.labels_
        elif hasattr(model,'transform'):
            out = model.transform(Q)
        else:
            out = model.predict(Q)
        fit.append((mid-start)*1000)
        pred.append((perf_counter()-mid)*1000)
    return round(median(fit[1:]),3), round(median(pred[1:]),3), out


def browser(name, opts, X, y=None, Q=None):
    data = dict(X=X.tolist(), y=None if y is None else y.tolist(), Q=None if Q is None else Q.tolist())
    handler.batch=json.dumps(data).encode()
    return page.evaluate("""async ([name,opts])=>{
      const ml=await import('./index.mjs')
      const {X,y,Q}=await (await fetch('/batch')).json()
      const fit=[],pred=[]
      let out
      for(let i=0;i<4;i++){
        const model=new ml[name](opts)
        const start=performance.now()
        if(name!=='BoostedModel') await model.fit(X,y)
        const mid=performance.now()
        out=Q ? (model.transform?await model.transform(Q):await model.predict(Q)) : model.labels_
        const stop=performance.now()
        if(i){fit.push(mid-start);pred.push(stop-mid)}
      }
      const med=a=>+a.sort((a,b)=>a-b)[1].toFixed(3)
      return [med(fit),med(pred),Array.from(out,v=>ArrayBuffer.isView(v)?Array.from(v):v)]
    }""",[name,opts])


with session() as (page,handler):
    page.evaluate("async ()=> (await import('./suite_test.mjs')).test()")
    print('model | python fit/predict | browser fit/predict | python/browser quality')
    for model,opts,y in models:
        name=type(model).__name__
        a,b,py=measure(model,x[:1024],y[:1024],x[1024:])
        c,d,js=browser(name,opts,x[:1024],y[:1024],x[1024:])
        metric=accuracy_score if y is classes else r2_score
        scores=[round(metric(y[1024:],v),4) for v in (py,js)]
        print(name,a,b,c,d,*scores)
        assert scores[1] >= (0.8 if y is classes else 0.65)
        if name in ('LinearRegression','KNeighborsClassifier','KNeighborsRegressor'):
            np.testing.assert_allclose(js,py,atol=1e-5)

    blobs=rng.normal(size=(512,4)).astype(np.float32)*0.15
    blobs+=np.repeat(np.arange(4),128)[:,None]*4
    for model,opts in [(cluster.DBSCAN(eps=0.5),{}),
                       (cluster.AgglomerativeClustering(n_clusters=4,linkage='single'),{'nClusters':4})]:
        name=type(model).__name__
        a,_,py=measure(model,blobs)
        c,_,js=browser(name,opts,blobs)
        print(name,a,'-',c,'-',adjusted_rand_score(py,js))
        assert adjusted_rand_score(py,js)==1
    a,b,py=measure(decomposition.PCA(n_components=2),x[:1024],Q=x[1024:])
    c,d,js=browser('PCA',{},x[:1024],Q=x[1024:])
    signs=np.sign((np.array(js)*py).sum(axis=0))
    print('PCA',a,b,c,d,'max error',np.max(np.abs(py-js*signs)))
    np.testing.assert_allclose(js*signs,py,atol=2e-4)
    for engine in ['xgboost','lightgbm','catboost']:
        for task,y in [('binary',classes),('regression',response)]:
            start=perf_counter()
            model,spec=train(engine,x[:1024],y[:1024],task)
            elapsed=1000*(perf_counter()-start)
            query=x[1024:]
            times=[]
            for _ in range(4):
                start=perf_counter()
                py=model.booster_.predict(query) if engine=='lightgbm' else model.predict(query)
                times.append(1000*(perf_counter()-start))
            if engine=='lightgbm' and task=='binary':
                py=(py>0.5).astype(int)
            _,ms,js=browser('BoostedModel',spec,x[:1],Q=query)
            np.testing.assert_allclose(js,py,atol=1e-5)
            print(engine,task,'cold fit+export',round(elapsed,2),'native/browser predict',
                  round(median(times[1:]),3),ms,'max error',float(np.max(np.abs(py-js))))
