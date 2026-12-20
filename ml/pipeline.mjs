import {rowViews,defaultRows,viewThreshold} from './rows.mjs'
import {native} from './native.mjs'
import {Model,positive,DenseMatrix} from './data.mjs'
import {gramGPU,scaleRows,reduce,project} from './gpu.mjs'
import {inspect,dense,denseRows,moments,scaleStats} from './cpu.mjs'

function center(x,n,d) {
  const mean=new Float64Array(d)
  for(let i=0;i<x.length;i+=d) for(let j=0;j<d;j++) mean[j]+=x[i+j]
  return mean.map(v=>v/n)
}
function prepareOutput(x,d,width,rows,target) {
  return async length=>{
    const flat=target?.flat??new Float32Array(length)
    const output=target?.rows??(rows?rowViews(flat,width):flat)
    await inspect(x,d)
    return {flat,output}
  }
}
const destinations=new WeakMap()
class Transformer extends Model {
  createOutput(n) {
    if(!this.nFeatures_) throw Error('Call fit first')
    const width=this.k??this.nFeatures_
    const flat=new Float32Array(positive(n)*width)
    const rows=Object.freeze(rowViews(flat,width))
    destinations.set(rows,{flat,rows,width,busy:false})
    return rows
  }
  async transformInto(X,rows) {
    const data=this.query(X,false)
    const target=destinations.get(rows)
    if(!target || target.busy || target.width!==(this.k??data.d) ||
        rows.length!==data.n || target.flat.length!==data.n*target.width ||
        data.x.buffer===target.flat.buffer)
      throw new RangeError('Expected an available, disjoint createOutput destination of matching shape')
    target.busy=true
    try {return await this._transform(data.x,true,target)}
    finally {target.busy=false}
  }
  transform(X,{output='rows'}={}) {
    if(output==='eager' || (output==='rows' && X instanceof Float32Array &&
        X.length<viewThreshold*this.nFeatures_)) return this._transform(X,true)
    const width=this.k??this.nFeatures_
    if(output==='rows') return this._transform(X,false).then(flat=>defaultRows(flat,width))
    if(output==='matrix') return this._transform(X,false).then(flat=>new DenseMatrix(flat,width))
    return Promise.reject(new RangeError('Expected rows, eager or matrix output'))
  }
  transformFlat(X) { return this._transform(X,false) }
  async fitTransform(X) {return (await this.fit(X)).transform(X)}
}
export class StandardScaler extends Transformer {
  async fit(X) {
    const {x,n,d}=this.train(X,this.backend_==='gpu')
    if(this.backend_==='gpu') {
      const mean=this.mean_=center(x,n,d)
      const v=await reduce(x,Float32Array.from(mean),n,d,`
        let delta=x[row*${d}u+h]-p[h];sum+=delta*delta;`)
      this.scale_=v.map(s=>Math.sqrt(s/n)||1)
    } else {
      const stats=this.backend_==='native'?native('scaleFit',x,d):await scaleStats(x,d)
      this.mean_=stats.subarray(0,d)
      this.scale_=stats.subarray(d)
    }
    return this
  }
  async _transform(X,rows,target) {
    const {x,d}=this.query(X,false)
    if(this.backend_==='cpu' && rows && !target)
      return denseRows(x,d,null,this.mean_,this.scale_,rowViews)
    if(this.backend_!=='gpu') {
      const out=this.backend_==='native'?native('scale',x,d,this.mean_,0,0,this.scale_):await dense(x,d,null,this.mean_,this.scale_,target?.flat)
      if(target && target.flat!==out) target.flat.set(out)
      return target?.rows??(rows?rowViews(out,d):out)
    }
    const params=new Float32Array(2*d)
    params.set(this.mean_)
    params.set(this.scale_,d)
    return scaleRows(x,params,d,prepareOutput(x,d,d,rows,target))
  }
}

// Symmetric cyclic Jacobi eigensolver. Columns of V hold eigenvectors.
function eigen(a,d) {
  const v=new Float64Array(d*d)
  for(let i=0;i<d;i++) v[i*d+i]=1
  for(let sweep=0;sweep<80;sweep++) {
    let changed=false
    for(let p=0;p<d;p++) for(let q=p+1;q<d;q++) {
      const u=a[p*d+p], w=a[q*d+q], h=a[p*d+q]
      if(Math.abs(h)<=1e-12*(Math.abs(u)+Math.abs(w))) continue
      changed=true
      const angle=Math.atan2(2*h,w-u)/2
      const c=Math.cos(angle),s=Math.sin(angle)
      for(let j=0;j<d;j++) {
        if(j!==p&&j!==q) {
          const l=a[j*d+p],r=a[j*d+q]
          a[p*d+j]=a[j*d+p]=c*l-s*r
          a[q*d+j]=a[j*d+q]=s*l+c*r
        }
        const l=v[j*d+p],r=v[j*d+q]
        v[j*d+p]=c*l-s*r
        v[j*d+q]=s*l+c*r
      }
      a[p*d+p]=c*c*u+s*s*w-2*c*s*h
      a[q*d+q]=s*s*u+c*c*w+2*c*s*h
      a[p*d+q]=a[q*d+p]=0
    }
    if(!changed) return v
  }
  throw new Error('PCA eigensolver failed to converge')
}

export class PCA extends Transformer {
  constructor({nComponents=2,...opts}={}) {
    super(opts)
    this.k=positive(nComponents)
  }
  async fit(X) {
    const {x,n,d}=this.train(X,false)
    if(n<2 || this.k>Math.min(n,d)) throw new RangeError('Invalid PCA dimensions')
    let cov
    if(this.backend_==='native') {
      const stats=native('moments',x,d)
      this.mean_=stats.subarray(0,d)
      cov=stats.subarray(d)
    } else if(this.backend_==='gpu') {
      this.mean_=await inspect(x,d,'mean')
      cov=await gramGPU(x,this.mean_)
    } else {
      const stats=await moments(x,d)
      this.mean_=stats.mean
      cov=stats.cov
    }
    for(let j=0;j<d;j++) for(let h=0;h<=j;h++) cov[h*d+j]=cov[j*d+h]/=(n-1)
    let v
    if(this.backend_==='native' && d<=512) {
      const pairs=native('jacobi',cov,d)
      for(let j=0;j<d;j++) cov[j*d+j]=pairs[j]
      v=pairs.subarray(d)
    } else v=eigen(cov,d)
    const order=Array.from({length:d},(_,i)=>i).sort((a,b)=>cov[b*d+b]-cov[a*d+a])
    this.explainedVariance_=order.slice(0,this.k).map(i=>cov[i*d+i])
    this.components_=Float32Array.from({length:this.k*d},(_,i)=>v[(i%d)*d+order[Math.floor(i/d)]])
    return this
  }
  async _transform(X,rows,target) {
    const {x,d}=this.query(X,false)
    if(this.backend_==='gpu')
      return project(x,this.components_,d,this.mean_,prepareOutput(x,d,this.k,rows,target))
    if(this.backend_==='cpu' && rows && !target)
      return denseRows(x,d,this.components_,this.mean_,null,rowViews)
    const out=this.backend_==='native'?native('pca',x,d,this.components_,this.k,0,this.mean_):
      await dense(x,d,this.components_,this.mean_,null,target?.flat)
    if(target && target.flat!==out) target.flat.set(out)
    return target?.rows??(rows?rowViews(out,this.k):out)
  }
}

export class Pipeline {
  constructor(steps) {
    if(!Array.isArray(steps)||!steps.length) throw new Error('Expected pipeline steps')
    this.steps=steps.slice(0,-1)
    this.model=steps.at(-1)
  }
  async fit(X,y) {
    for(const step of this.steps) X=await step.fitTransform(X)
    await this.model.fit(X,y)
    return this
  }
  async predict(X) {
    for(const step of this.steps) X=await step.transform(X)
    return this.model.predict(X)
  }
}
