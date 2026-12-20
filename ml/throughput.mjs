// Optional Node driver. Start ml/serve.mjs before running.
import {writeFileSync} from 'node:fs'
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright')
const browser=await chromium.launch({channel:'chromium'})
try {
  const page=await browser.newPage()
  await page.goto('http://127.0.0.1:'+(process.argv[2]||8082))
  const report=await page.evaluate(async()=>{
    const ml=await import('./index.mjs')
    const controls=await (await import('./profile.mjs')).profileTransformCosts()
    const results=[]
    async function time(call,count) {
      const samples=[]
      for(let i=0;i<14;i++) {
        const start=performance.now()
        await call()
        if(i>=3) samples.push((performance.now()-start)/count)
      }
      return samples.sort((a,b)=>a-b)[5]
    }
    function check(a,b) {
      if(a.length!==b.length || a.some((r,i)=>r.some((x,j)=>x!==b[i][j])))
        throw Error('Inconsistent throughput output')
    }
    for(const name of ['PCA','StandardScaler']) {
      for(const [d,m] of [[8,512],[16,16384]]) {
        const count=m===512?16:3
        let seed=301
        const data=Float32Array.from({length:(1024+m*count)*d},()=>{
          seed=(Math.imul(seed,1664525)+1013904223)>>>0
          return seed/4294967296-0.5
        })
        const queries=Array.from({length:count},(_,i)=>data.subarray((1024+i*m)*d,(1024+(i+1)*m)*d))
        for(const backend of ['cpu','gpu']) {
          const model=await new ml[name]({backend,nFeatures:d}).fit(data.subarray(0,1024*d))
          const dest=model.createOutput(m)
          const ref=[]
          const sequential=await time(async()=>{
            for(let i=0;i<count;i++) ref[i]=await model.transform(queries[i])
          },count)
          const reuse=await time(async()=>{
            for(const q of queries) await model.transformInto(q,dest)
          },count)
          check(dest,ref.at(-1))
          const result={name,m,backend,sequential,reuse}
          if(backend==='gpu' && m===512) {
            let batch
            result.concurrent=await time(async()=>{
              batch=await Promise.all(queries.map(q=>model.transform(q)))
            },count)
            batch.forEach((out,i)=>check(out,ref[i]))
          }
          results.push(result)
        }
      }
    }
    // Independent queries on one fitted model. Include input validation,
    // readback and label conversion in both measurements.
    const training=Float32Array.from({length:1024*8},(_,i)=>Math.sin(i*i/416))
    const y=Float32Array.from({length:1024},(_,i)=>2*training[i*8]+training[i*8+1])
    const queries=Array.from({length:16},(_,j)=>Float32Array.from({length:512*8},
      (_,i)=>Math.cos(i*i/712+j)))
    for(const name of ['LinearRegression','LogisticRegression','LinearSVC','RandomForestRegressor']) {
      const labels=name==='LinearRegression'||name==='RandomForestRegressor'?
        y:y.map(v=>Number(v>0))
      const model=await new ml[name]({backend:'gpu',nFeatures:8,nEstimators:15,maxDepth:8}).fit(training,labels)
      const ref=[]
      const sequential=await time(async()=>{
        for(let i=0;i<queries.length;i++)ref[i]=await model.predict(queries[i])
      },queries.length)
      let batch
      const concurrent=await time(async()=>{
        batch=await Promise.all(queries.map(q=>model.predict(q)))
      },queries.length)
      batch.forEach((out,i)=>{
        if(out.length!==ref[i].length||out.some((v,j)=>v!==ref[i][j])) throw Error(name+' batching mismatch')
      })
      results.push({name,m:512,backend:'gpu',sequential,concurrent})
    }
    return {controls,results}
  })
  console.log(report)
  writeFileSync(new URL('./throughput-results.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
} finally {await browser.close()}
