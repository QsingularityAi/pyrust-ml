import {PCA,StandardScaler,DenseMatrix,LinearRegression,DecisionTreeRegressor,RandomForestClassifier} from './index.mjs'
import {matrix} from './data.mjs'
function check(ok) {if(!ok) throw Error('Dense matrix regression')}
async function reject(f) {
  try {await f()} catch(e) {if(e instanceof RangeError) return;throw e}
  throw Error('Invalid matrix accepted')
}
export async function testMatrix(backend) {
  for(const T of [DecisionTreeRegressor,RandomForestClassifier]) {
    const model=new T({backend,nEstimators:5})
    const data=Array.from({length:128},(_,i)=>[i%2])
    const labels=data.map(row=>row[0])
    await model.fit(data,labels)
    check((await model.predict([[0],[1]])).join()==='0,1')
    await model.fit(data,labels.map(v=>1-v))
    check((await model.predict([[0],[1]])).join()==='1,0')
    await reject(()=>model.predict(Float32Array.of(NaN)))
  }
  const d=17,n=8221
  const x=Float32Array.from({length:n*d+3},(_,i)=>Math.sin(i*i/512)*(1+i%d)).subarray(3)
  for(const T of [PCA,StandardScaler]) {
    const model=await new T({backend,nFeatures:d}).fit(x)
    const width=T===PCA?2:d
    const rows=await model.transform(x)
    const packed=await model.transform(x,{output:'matrix'})
    check(packed instanceof DenseMatrix && Array.isArray(rows))
    check(packed.shape[0]===n && packed.shape[1]===width)
    check(matrix(packed).x===packed.values && packed.values.buffer!==rows[0].buffer)
    for(let i=0;i<n;i++) for(let j=0;j<width;j++)
      check(rows[i][j]===packed.values[i*width+j])
    const again=await model.transform(x,{output:'matrix'})
    check(again.values.buffer!==packed.values.buffer)
    const v=rows[n-1][0]
    packed.row(n-1)[0]=42
    check(packed.values[(n-1)*width]===42 && again.row(n-1)[0]===v)
    await reject(()=>packed.row(n))
    await reject(()=>matrix(packed,width+1))
    await reject(()=>model.transform(x,{output:'unknown'}))
    const bad=x.slice()
    bad[bad.length-1]=Infinity
    await reject(()=>model.transform(bad))
    await reject(()=>model.transform(bad,{output:'matrix'}))
    const second=await new StandardScaler({backend}).fit(again)
    const chained=await second.transform(again,{output:'matrix'})
    const flat=await second.transformFlat(rows)
    check(chained.values.every((value,i)=>value===flat[i]))
  }
  await reject(()=>new DenseMatrix(x,0))
  const q=new DenseMatrix(Float32Array.of(1,2,3,4),2)
  await reject(()=>new LinearRegression({backend,nFeatures:1}).fit(q,[0,1]))
}
