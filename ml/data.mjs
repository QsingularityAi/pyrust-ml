import {configure} from './auto.mjs'
// A dense result owns a fresh, fully computed row-major buffer. No row
// objects are allocated until a caller explicitly requests a view.
export class DenseMatrix {
  constructor(values,columns) {
    if(!(values instanceof Float32Array) || !values.length ||
        !Number.isSafeInteger(columns) || columns<=0 || values.length%columns)
      throw new RangeError('Invalid dense matrix shape')
    this.values=values
    this.shape=Object.freeze([values.length/columns,columns])
    Object.freeze(this)
  }
  row(i) {
    const [n,d]=this.shape
    if(!Number.isInteger(i)||i<0||i>=n || this.values.length!==n*d)
      throw new RangeError('Invalid dense row')
    return this.values.subarray(i*d,(i+1)*d)
  }
}

export function matrix(X, d, validate = true) {
  let x
  if(X instanceof DenseMatrix) {
    d??=X.shape[1]
    if(d!==X.shape[1] || X.values.length!==X.shape[0]*d) throw new RangeError('Dense matrix shape mismatch')
    X=X.values
  }
  if (X instanceof Float32Array) {
    x = X
  } else if (Array.isArray(X)) {
    d ??= X[0]?.length
    if(!Number.isSafeInteger(d) || d<1 || X[0]?.length!==d)
      throw new TypeError('Expected rectangular numeric rows')
    x = new Float32Array(X.length*d)
    for(let i=0;i<X.length;i++) {
      const row=X[i]
      if(row instanceof Float32Array && row.length===d) {
        x.set(row,i*d)
        continue
      }
      if(!Array.isArray(row)||row.length!==d) throw new TypeError('Expected rectangular numeric rows')
      for(let j=0;j<d;j++) {
        const v=row[j]
        if(!Number.isFinite(v)) throw new TypeError('Expected finite numeric values')
        x[i*d+j]=v
      }
    }
  }
  if (!x?.length || !Number.isSafeInteger(d) || d < 1 || x.length % d)
    throw new RangeError('Invalid matrix or feature count')
  // Leave headroom for f32 squared differences and their sum.
  const limit = Math.sqrt(3e38/d)/2
  if (validate) for (let i = 0; i < x.length; i++)
    if (!(Math.abs(x[i]) <= limit)) throw new RangeError('Scale features to finite f32 values')
  return {x, d, n: x.length/d}
}

export function positive(v) {
  if (!Number.isSafeInteger(v)||v<1) throw new RangeError('Expected positive integer')
  return v
}
export function real(v) {
  if (!Number.isFinite(v)||v<=0) throw new RangeError('Expected positive number')
  return v
}
export function targets(y,n) {
  if(y?.length!==n) throw new TypeError('Expected one target per sample')
  const out=new Float64Array(n)
  for(let i=0;i<n;i++) {
    if(!Number.isFinite(y[i])) throw new TypeError('Expected finite numeric targets')
    out[i]=y[i]
  }
  return out
}
export function argmax(values) {
  let best=0
  for (let j=1;j<values.length;j++) if(values[j]>values[best]) best=j
  return best
}
export class Model {
  constructor({nFeatures,backend='auto'}={}) {
    this.nFeatures=nFeatures
    configure(this,backend)
  }
  train(X,validate=true) {
    const data=matrix(X,this.nFeatures,validate)
    this.nFeatures_=data.d
    return data
  }
  query(X,validate=true) {
    if (!this.nFeatures_) throw new Error('Call fit first')
    return matrix(X,this.nFeatures_,validate)
  }
  encode(y,n) {
    if(y?.length!==n) throw new RangeError('Expected one label per row')
    // Common binary labels need neither a hash table nor per-row Map lookups.
    if(ArrayBuffer.isView(y) && n) {
      const binary=new Uint32Array(n)
      let seen=0,i=0
      for(;i<n;i++) {
        const v=y[i]
        if(v!==0 && v!==1) break
        binary[i]=v
        seen|=1<<v
      }
      if(i===n && seen===3) {this.classes_=[0,1];return binary}
    }
    const classes=[...new Set(y)]
    if(classes.length<2 || !classes.every(v=>typeof v===typeof y[0] &&
        (typeof v==='string'||Number.isFinite(v)))) throw new TypeError('Expected two or more classes')
    if(typeof y[0]==='number') classes.sort((a,b)=>a-b)
    else classes.sort()
    this.classes_=classes
    const map=new Map(classes.map((v,i)=>[v,i]))
    const ids=new Uint32Array(n)
    for(let i=0;i<n;i++) ids[i]=map.get(y[i])
    return ids
  }
}
