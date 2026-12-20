// Start the local server first. Install playwright as an optional test dependency.
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright')
const browser=await chromium.launch({channel:'chromium'})
try {
  const page=await browser.newPage()
  page.on('console',m=>console.log(m.text()))
  await page.goto('http://127.0.0.1:'+(process.argv[2]||8082))
  await page.evaluate(async()=>{
    const {profile}=await import('./profile.mjs')
    for(const backend of ['cpu','gpu']){
      const rows=await profile({backend,rows:512,features:8,rounds:1})
      if(rows.length!==18) throw Error('Missing profile')
      await (await import('./matrix_test.mjs')).testMatrix(backend)
      console.log(backend,rows.length,'profiles complete')
    }
    const ml=await import('./index.mjs')
    await (await import('./auto_test.mjs')).testAuto()
    await (await import('./numeric_test.mjs')).testNumerics()
    await (await import('./suite_test.mjs')).test()
    for(const b of ['cpu','gpu']) await (await import('./test.mjs')).test(b)
    const X=Array.from({length:513},(_,i)=>[Math.sin(i),Math.cos(i*3),Math.cos(i/17)])
    const labels=X.map(([a,b])=>Number(a+b>0))
    const target=X.map(([a,b])=>2*a+b+0.4)
    for(const name of ['LinearRegression','LinearSVC','LogisticRegression','KNeighborsClassifier',
        'DecisionTreeClassifier','DecisionTreeRegressor','RandomForestClassifier',
        'RandomForestRegressor','GradientBoostingClassifier','GradientBoostingRegressor',
        'KNeighborsRegressor','GaussianNB','StandardScaler','PCA','DBSCAN','AgglomerativeClustering']) {
      const results=[]
      for(const backend of ['cpu','gpu']){
        const m=new ml[name]({backend})
        await m.fit(X,name==='LinearRegression'||name.endsWith('Regressor')?target:labels)
        const out=m.predict?await m.predict(X):m.transform?await m.transform(X):m.labels_
        results.push(Array.from(out).flatMap(v=>typeof v==='number'?[v]:Array.from(v)))
      }
      const error=Math.max(...results[0].map((v,i)=>Math.abs(v-results[1][i])))
      console.log(name,error)
      if(!(error<0.001)) throw Error(name+' failed CPU/GPU comparison')
    }
  })
} finally {await browser.close()}
