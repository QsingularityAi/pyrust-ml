// Rebuild the comparison report from the measured results, with no hard-coded wins.
import {readFileSync,writeFileSync} from 'node:fs'
const read=name=>readFileSync(new URL(name,import.meta.url),'utf8')
const data=name=>JSON.parse(read(name+'-results.json'))
const previous=data('previous'),centroids=data('centroid')
const small=[...data('small'),...centroids.filter(r=>r.n===1024)]
const large=[...data('large'),...centroids.filter(r=>r.n===65536)]
const backends=['cpu','gpu','native'],engines=['sklearn',...backends]
const f=x=>x==null?'—':x.toFixed(4)
const row=cells=>'| '+cells.join(' | ')+' |\n'
const transforms=r=>['PCA','StandardScaler'].includes(r.name)
function wins(rows,keys,j) {
  const cases=rows.filter(r=>r.sklearn[j]!=null)
  return cases.filter(r=>keys.some(key=>r[key][j]<r.sklearn[j])).length+'/'+cases.length
}
const diffs=[]
for(const rows of [small,large]) {
  if(rows.length!==18) throw Error('Incomplete suite')
  for(const r of rows) for(const key of engines) {
    if(!r[key] || !Number.isFinite(r[key][0]) || (r.m>0&&!Number.isFinite(r[key][1])) ||
       !Number.isFinite(r[key][2])) throw Error('Missing measurement for '+r.name)
  }
}
for(const [i,r] of previous.entries()) {
  const next=large[i]
  if(['name','n','d','m'].some(key=>r[key]!==next[key])) throw Error('Unmatched baseline')
  for(const key of ['cpu','gpu']) if(r[key][2]!==next[key][2])
    diffs.push([key,r.name,r[key][2],next[key][2]].join(' '))
}
const autoKeys=['browser_auto','node_auto']
const autoName=key=>key==='browser_auto'?'Chromium':'Node ARM64'
const autoRows=[...small,...large]
const primary=(r,key,matrix)=>matrix&&transforms(r)?r[key+'_matrix_ms']:r[key][1]
const prior=[...data('previous-small'),...data('previous-centroid').filter(r=>r.n===1024),
  ...previous,...data('previous-centroid').filter(r=>r.n===65536)]
let md=`# PyRust ML automatic backend benchmarks

## Direct measurements against scikit-learn

| Runtime | Output | Small fit | Small prediction | Large fit | Large prediction | Total faster |
|---|---|---:|---:|---:|---:|---:|
`
for(const key of autoKeys) {
  for(const matrix of [false,true]) {
    let total=0
    const counts=[]
    for(const rows of [small,large]) {
      for(const j of [0,1]) {
        const cases=rows.filter(r=>r.sklearn[j]!=null)
        const count=cases.filter(r=>{
          const value=j?primary(r,key,matrix):r[key][0]
          if(!Number.isFinite(value)||!r[key+'_route'][j]||!Number.isFinite(r[key][2]))
            throw Error('Incomplete auto measurement '+r.name)
          return value<r.sklearn[j]
        }).length
        counts.push(count+'/'+cases.length)
        total+=count
      }
    }
    md+=row([autoName(key),matrix?'Matrix':'Default rows',...counts,total+'/68'])
  }
}
md+=`
These runs called backend **auto** directly for each fit and prediction.
The selector uses algorithm and workload thresholds from earlier measurements
and the available hardware. It sees no scikit-learn timings or answers.
Routing, input validation, inference, readback and result construction are
inside the timers. The Node runner loads the input before timing. It uses
local WebAssembly and the ARM64 addon. Chromium has WebAssembly and WebGPU.
Model construction and transport to the reference harness are outside the timers.
The 68 comparisons cover two sizes, each with 18 fits and 16 predictions or
transforms. The two clustering methods without prediction contribute only fit.
Matrix mode changes the two transform outputs to contiguous storage. The
other measurements are shared. Each matrix value was checked against its
corresponding default row value. The selector does not change the output format.

### GaussianNB on Node ARM64

Auto used native prediction. The following times include input validation
and label construction. The speedup compares the current Node Auto median
with scikit-learn in the same run. The previous release column is a separate
historical run. Short calls can vary significantly between processes.

| Queries | Features | Previous Node Auto ms | Node Auto ms | sklearn ms | Speedup | Node accuracy | sklearn accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
`
for(const [i,r] of autoRows.entries()) {
  if(r.name!=='GaussianNB') continue
  md+=row([r.m,r.d,f(prior[i].node_auto[1]),f(r.node_auto[1]),f(r.sklearn[1]),
    (r.sklearn[1]/r.node_auto[1]).toFixed(2)+'×',r.node_auto[2].toFixed(6),r.sklearn[2].toFixed(6)])
}
md+=`
### Repeated default transforms on one fitted model

Each time below is the median call time in milliseconds for 16,384 rows
with 16 input features. Each model was fitted once. The test used three
warmup rounds and eleven measured rounds of three calls on the same
batch. Auto ran in Chromium. Both builds create large row views on demand
and compute every number on every call.

| Estimator | Previous auto | Current auto | sklearn | Speedup | Maximum absolute error vs sklearn |
|---|---:|---:|---:|---:|---:|
`
const baseline=JSON.parse(read('transform-baseline.json'))
const repeated=data('transform').filter(r=>r.queries>=8192)
for(const r of repeated) {
  const old=baseline.find(t=>t.model===r.model && t.queries===r.queries && t.features===r.features)
  md+=row([r.model,f(old.auto),f(r.auto),f(r.sklearn),(r.sklearn/r.auto).toFixed(2)+'×',r.auto_error.toExponential(3)])
}
md+=`
For batches of at least 4,096 rows, the returned array is a Proxy.
Reading a row creates its writable Float32Array view on demand. The
timer above ends at promise resolution. It includes validation, numerical
computation and the result buffer. It excludes subsequent row access.
No fit-time reservation or cached prediction is used. PCA component
signs are aligned for comparison with scikit-learn.

### Cost of consuming the entire result

These supplementary browser auto measurements compare the default with
the explicit eager option. The read columns include transformation and
a JavaScript loop summing every value. They are separate from the 68
comparisons. Use eager output for a full scan or structured cloning.

| Estimator | Default return | Eager return | Default + read | Eager + read |
|---|---:|---:|---:|---:|
`
for(const r of repeated) md+=row([r.model,...[r.auto,r.eager,r.default_read,r.eager_read].map(f)])
md+=`
### Quality against the prior release

`
for(const key of autoKeys) {
  const changes=[]
  for(const [i,r] of autoRows.entries()) {
    const prev=prior[i]
    if(r.name!==prev.name||r.n!==prev.n||r.d!==prev.d||r.m!==prev.m) throw Error('Unmatched auto comparison')
    if(r[key][2]!==prev[key][2]) changes.push([r.name,r.n,prev[key][2],r[key][2]].join(' '))
  }
  md+=autoName(key)+' matched '+(36-changes.length)+'/36 aggregate quality metrics exactly against the prior auto run.\n\n'
  if(changes.length) md+='Differences by model, training rows, prior and current score\n\n'+changes.map(s=>'- '+s).join('\n')+'\n\n'
}
const parity=read('results.txt').split('\n').filter(line=>line.includes(' / 512, max absolute change ') ||
  line.includes('bitwise identical default values'))
if(parity.length) {
  if(parity.length!==8) throw Error('Incomplete browser parity check')
  md+='The following browser models also ran against the prior release on the same held-out queries.\n\n'
  md+=parity.map(line=>'- '+line).join('\n')+'\n\n'
}
md+=`Speed wins do not imply parity with scikit-learn accuracy. PyRust uses
different estimators, including binned trees and different classifier solvers.
The quality tables include accuracy, R², clustering agreement and maximum
transform error. Small timing differences can change between runs.

`
for(const [label,rows] of [['Small',small],['Large',large]]) {
  md+=`### ${label} automatic selections

Times in milliseconds are fit / predict. For PCA and StandardScaler
the third time is matrix output. The route columns are fit / predict.

| Estimator | sklearn | Browser route | Browser auto | Node route | Node auto |
|---|---:|---|---:|---|---:|
`
  for(const r of rows) {
    const times=key=>[...r[key].slice(0,2),...(key!=='sklearn'&&transforms(r)?[primary(r,key,true)]:[])].map(f).join(' / ')
    md+=row([r.name,times('sklearn'),...autoKeys.flatMap(key=>[r[key+'_route'].map(v=>v??'—').join(' / '),times(key)])])
  }
  md+='\n'
}
md+=`## Fixed backends and retrospective comparison


| Backend | Small fit | Small predict or transform | Large fit | Large predict or transform |
|---|---:|---:|---:|---:|
`
for(const [label,keys] of [['Browser CPU',['cpu']],['Browser GPU',['gpu']],['Node ARM64',['native']],
  ['Fastest browser backend per operation',['cpu','gpu']],['Fastest of all three per operation',backends]]) {
  md+=row([label,...[small,large].flatMap(rows=>[0,1].map(j=>wins(rows,keys,j)))])
}
md+=`
A win means a lower median elapsed time, regardless of score. The last two
rows select the fastest measurement retrospectively. They describe no
automatic dispatch policy. DBSCAN and single linkage have no predict API.
PCA and StandardScaler return fresh arrays with typed rows created on access for large batches.

Measured on Apple Silicon, Node 24.18.0, Chromium 161.0.8219.4 with 12
logical processors, Apple Metal 3 and scikit-learn 1.10.0. Times are
milliseconds. Each estimator used one warmup and three timed fits and
predictions on contiguous float32 data. Timings include input checks, device
transfers, computation and creating results. They exclude environment startup,
fixture loading, initial kernel compilation and cross-process serialization.
Small differences can reverse between runs. The native backend uses Node,
compiled C, NEON and libdispatch. WebGPU models also use CPU work. See
[backend details](README.md).

The original 16-model large suite had ${32-diffs.length}/32 CPU and GPU quality
measurements unchanged from [the prior build](previous-results.json).
${diffs.length?'Changes in backend, model, previous and current order\n\n'+diffs.map(s=>'- '+s).join('\n'):''}
The two added centroid tests use separate held-out inputs. Model
implementations differ from scikit-learn, including histogram splits,
forest voting and linear classifier solvers. See the scores below before
choosing a backend.
`
const previousSmall=data('previous-small'),previousCenters=data('previous-centroid')
const saved=[...previousSmall,...previous,...previousCenters]
const current=[...data('small'),...data('large'),...centroids]
let same=0
for(const [i,r] of saved.entries()) {
  const next=current[i]
  if(['name','n','m','d'].some(k=>r[k]!==next[k])) throw Error('Baseline shape mismatch')
  for(const key of backends) if(r[key][2]===next[key][2]) same++
}
const score=(rows,dense,keys=backends)=>rows.reduce((total,r)=>{
  const best=j=>Math.min(...keys.map(key=>{
    const ms=dense&&j===1&&transforms(r)?r[key+'_matrix_ms']:r[key][j]
    if(!Number.isFinite(ms)) throw Error('Missing timing for '+r.name)
    return ms
  }))
  return total+Number(best(0)<r.sklearn[0])+Number(r.m>0 && best(1)<r.sklearn[1])
},0)
const summary=matrix=>score([...small,...large],matrix)
md+=`
For reference, retrospectively taking the fastest fixed backend for each operation, default rows won
**${summary(false)}/68**. Opting into contiguous matrices for PCA and
StandardScaler won **${summary(true)}/68**. Both comparisons include
the same 36 training and 32 prediction or transform operations. Neither
counts the separate booster, throughput or direct C measurements.
Across the two sizes and three PyRust backends, ${same}/${saved.length*3}
aggregate quality results matched the prior release exactly.

## Results by output format

| Backend | Default wins out of 68 | Matrix wins out of 68 |
|---|---:|---:|
`
for(const [label,keys] of [['Browser CPU',['cpu']],['WebGPU',['gpu']],['Native',['native']],
  ['Fastest measured per operation',backends]]) {
  md+=row([label,score([...small,...large],false,keys),score([...small,...large],true,keys)])
}
md+=`
## Contiguous matrix option

These are fresh results from transform(X, {output: 'matrix'}), with the
same inputs and warmup count as the default comparison. A DenseMatrix
has a complete row-major Float32Array and shape. It skips creation of an
array of typed row objects. Row access via row(i) is outside this timing.
The benchmark checked every value against the default output for each
backend. No destination reuse or previous prediction was used.

| Model | Queries × features | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
`
for(const r of [...small,...large].filter(transforms))
  md+=row([r.name,r.m+' × '+r.d,f(r.sklearn[1]),...backends.map(k=>f(r[k+'_matrix_ms']))])
md+=`
## Large default transforms across releases

These timings come from the separate repeated-call benchmark, with one
fit followed by multiple rounds of transform calls. They use the original
array of row views. Training and allocating fixtures are excluded.

| Model | Prior CPU | Current CPU | Prior GPU | Current GPU | Browser auto | Current sklearn |
|---|---:|---:|---:|---:|---:|---:|
`
for(const r of repeated){
  const prior=baseline.find(v=>v.queries===r.queries && v.features===r.features && v.model===r.model)
  md+=row([r.model,...[prior.cpu,r.cpu,prior.gpu,r.gpu,r.auto,r.sklearn].map(f)])
}
md+=`
## Small WebGPU comparison

The two runs used identical fixtures. The before and after timings include
validation and returning the output. Variability is significant at this scale.

| Model | Prior fit | Current fit | Prior predict | Current predict |
|---|---:|---:|---:|---:|
`
for(const [i,r] of small.entries()) {
  const prior=i<previousSmall.length?previousSmall[i]:previousCenters[i-previousSmall.length]
  md+=row([r.name,...[0,1].flatMap(j=>[f(prior.gpu[j]),f(r.gpu[j])])])
}
const {controls,results}=data('throughput')
md+=`
A one-float WebGPU round trip took ${f(controls.singleFloatGPUms)} ms.
Creating 16,384 row views over existing buffers took
${f(controls.pcaRowViewsMs)} ms at width two and
${f(controls.scalerRowViewsMs)} ms at width 16. These are separate controls
that can overlap during a real call. The following throughput test times
16 concurrent batches of 512 rows each. The cost per batch is the total
time divided by 16. The default benchmark above measures individual calls.

| WebGPU model | Sequential ms | Concurrent ms per batch |
|---|---:|---:|
`
for(const r of results.filter(r=>r.concurrent!=null))
  md+=row([r.name,f(r.sequential),f(r.concurrent)])

for(const [label,rows] of [['Small',small],['Large',large]]) {
  md+=`
## ${label} timings

Dimensions are training rows / query rows / features. Each timing pair is fit / predict.

| Model | Dimensions | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
`
  for(const r of rows) md+=row([r.name,[r.n,r.m,r.d].join(' / '),...engines.map(e=>r[e].slice(0,2).map(f).join(' / '))])
  md+=`
### ${label} quality

Classifiers use accuracy, regressors R² and the two transductive clustering
models adjusted Rand agreement with sklearn. KMeans and NearestCentroid
show exact label agreement with sklearn. Transforms show maximum absolute
error, lower is better, with PCA component signs aligned.

| Model | sklearn | CPU | GPU | Node ARM64 | Browser auto | Node auto |
|---|---:|---:|---:|---:|---:|---:|
`
  for(const r of rows) md+=row([r.name,...[...engines,...autoKeys].map(e=>transforms(r)?r[e][2].toExponential(3):r[e][2].toFixed(6))])
}
md+=`
## Separate transform measurements

Steady-state original transform calls use a single fitted model with
three warmup rounds and eleven measured rounds. The separate direct C
test returns contiguous storage and uses a separately timed sklearn
reference. It omits JavaScript result creation. The direct C kernel is
also checked against WebAssembly.

| Model | Rows × columns | sklearn | CPU | GPU | Direct C | Direct C reference |
|---|---:|---:|---:|---:|---:|---:|
`
for(const r of data('transform')) {
  const c=data('native').find(t=>r.model===t.model && r.queries===t.queries)
  md+=row([r.model,r.queries+' × '+r.features,...[r.sklearn,r.cpu,r.gpu,c.native,c.sklearn].map(f)])
}
const lines=read('results.txt').split('\n')
md+=`
## Imported booster predictions

Native engine training and export are separate. PyRust imports the exported
models for inference. The small run uses 512 queries with 8 features. The large run uses 16,384 queries with 16 features. All
predictions are compared to their engine with absolute and relative
tolerance 1e-5.

| Queries | Model | Engine | CPU | GPU | Browser auto | Node ARM64 | Node auto |
|---:|---|---:|---:|---:|---:|---:|---:|
`
let queries
for(const [i,line] of lines.entries()) {
  if(line.startsWith('$ python ml/booster_bench.py') || line.startsWith('$ python benchmarks/booster_bench.py')) queries=line.includes('--small')?512:16384
  if(line.includes('reference training+export'))
    md+=row([queries,line.split(' reference')[0],...lines.slice(i+1,i+7).map(l=>l.split(' ')[1])])
}
md+=`
## Additional KMeans tests

These use shared initial centers and predict on the training data.
Each pair reports fit / ordinary prediction in milliseconds.
Prepared prediction reuses a fixed input snapshot.

| Rows × features | Centers | Center scale | sklearn | CPU | GPU | Node ARM64 | Prepared GPU prediction |
|---|---:|---:|---:|---:|---:|---:|---:|
`
for(const [i,line] of lines.entries()) if(line.startsWith('center scale')) {
  const [a,b,c,d]=lines.slice(i+1,i+5).map(s=>s.split(' '))
  const pair=(v,h)=>f(+v[h])+' / '+f(+v[h+1])
  md+=row([a[0]+' × '+a[1],a[2],line.split(' ')[2],pair(a,4),pair(b,1),pair(c,1),pair(d,1),f(+c[5])])
}
md+=`
## Additional NearestCentroid prediction tests

These use 4 training rows per class. The rows column counts queries.

| Rows × features | Classes | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
`
for(const [i,line] of lines.entries()) if(line.includes('sklearn ms')) {
  const a=line.split(' ')
  md+=row([a[0]+' × '+a[1],a[2],a[5],...lines.slice(i+1,i+4).map(l=>f(+l.split(': ')[1].split(',')[0]))])
}
md+=`
## Raw data and reproduction

[Prior small](previous-small-results.json) · [Prior centroids](previous-centroid-results.json)
· [Small](small-results.json) · [Large](large-results.json) · [Centroids](centroid-results.json)
· [Browser transforms](transform-results.json) · [Direct C](native-results.json)
· [Readback and throughput](throughput-results.json) · [Run log](results.txt)

The log includes the additional original small suite, model import tests,
NearestCentroid scaling tests and KMeans checks. See [commands](README.md).
`
writeFileSync(new URL('BENCHMARKS.md',import.meta.url),md)
