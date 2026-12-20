import {native} from './native.mjs'
import {Model,positive,real,targets,argmax} from './data.mjs'
import {project,gramGPU,binaryFit} from './gpu.mjs'
import {inspect,ols,fitLocal,parallelFit,dense} from './cpu.mjs'

export class LinearRegression extends Model {
  async fit(X,y) {
    const {x,d,n}=this.train(X,false)
    const rhs=targets(y,n)
    if(n<=d) throw new RangeError('OLS requires more observations than features')
    {
      // Center before forming the Gram matrix. Fall back to QR on poor pivots.
      let mean,base,a,b
      if(this.backend_!=='gpu') {
        const stats=this.backend_==='native'?native('ols',x,d,rhs):await ols(x,d,rhs)
        mean=stats.subarray(0,d)
        a=stats.subarray(d,d+d*d)
        b=stats.subarray(d+d*d,-1)
        base=stats.at(-1)
      } else {
        mean=await inspect(x,d,'mean')
        base=0
        for(let i=0;i<n;i++) base+=rhs[i]
        base/=n
        const gramPromise=gramGPU(x,mean)
        b=new Float64Array(d)
        for(let i=0;i<n;i++) for(let j=0;j<d;j++) b[j]+=(rhs[i]-base)*(x[i*d+j]-mean[j])
        a=await gramPromise
      }
      if(cholesky(a,b,d)) {
        this.coef_=Float32Array.from(b)
        this.intercept_=base-mean.reduce((v,m,j)=>v+m*b[j],0)
        return this
      }
    }
    // Householder QR with an intercept column.
    const p=d+1, a=new Float64Array(n*p)
    for(let i=0;i<n;i++) {
      a.set(x.subarray(i*d,(i+1)*d),i*p)
      a[i*p+d]=1
    }
    for(let j=0;j<p;j++) {
      let norm=0
      for(let i=j;i<n;i++) norm+=a[i*p+j]**2
      norm=Math.sqrt(norm)
      if(norm<1e-12) throw new RangeError('Rank-deficient design matrix')
      const diag=a[j*p+j]>0 ? -norm : norm
      a[j*p+j]-=diag
      const scale=-diag*a[j*p+j]
      for(let col=j+1;col<=p;col++) {
        let dot=0
        for(let i=j;i<n;i++) dot+=a[i*p+j]*(col===p?rhs[i]:a[i*p+col])
        for(let i=j;i<n;i++) {
          const delta=a[i*p+j]*dot/scale
          if(col===p) rhs[i]-=delta
          else a[i*p+col]-=delta
        }
      }
      a[j*p+j]=diag
    }
    for(let i=d;i>=0;i--) {
      for(let j=i+1;j<p;j++) rhs[i]-=a[i*p+j]*rhs[j]
      rhs[i]/=a[i*p+i]
    }
    this.coef_=Float32Array.from(rhs.subarray(0,d))
    this.intercept_=rhs[d]
    return this
  }
  async predict(X) {
    const {x,d,n}=this.query(X,false)
    const s=await predictScores(this,x,d,this.coef_)
    const result=new Float64Array(n)
    for(let i=0;i<n;i++) result[i]=s[i]+this.intercept_
    return result
  }
}

function cholesky(a,b,d) {
  for(let i=0;i<d;i++) {
    for(let j=0;j<=i;j++) {
      let v=a[i*d+j]
      for(let t=0;t<j;t++) v-=a[i*d+t]*a[j*d+t]
      if(i===j && !(v>1e-4*a[i*d+i])) return false
      a[i*d+j]=i===j?Math.sqrt(v):v/a[j*d+j]
    }
    for(let j=0;j<i;j++) b[i]-=a[i*d+j]*b[j]
    b[i]/=a[i*d+i]
  }
  for(let i=d-1;i>=0;i--) {
    for(let j=i+1;j<d;j++) b[i]-=a[j*d+i]*b[j]
    b[i]/=a[i*d+i]
  }
  return true
}

async function predictScores(model,x,d,w) {
  if(model.backend_==='native') return native('scores',x,d,w,w.length/d)
  if(model.backend_==='gpu') return (await Promise.all([project(x,w,d),inspect(x,d)]))[0]
  return dense(x,d,w)
}

async function binaryCPU(x,y,d,model) {
  if(model.backend_==='native') return native('binary',x,d,y,model.maxIter,Number(!!model.hinge),
    Float64Array.of(model.learningRate,model.l2))
  if(x.length>=131072) {
    const result=await parallelFit(x,y,d,model)
    if(result) return result
  }
  return fitLocal(x,y,d,model)
}

function softmax(row) {
  const max=row[argmax(row)]
  let sum=0
  for(let j=0;j<row.length;j++) sum+=(row[j]=Math.exp(row[j]-max))
  for(let j=0;j<row.length;j++) row[j]/=sum
  return row
}

class LinearClassifier extends Model {
  constructor({maxIter=100, learningRate=0.2, l2=0.001,...opts}={}) {
    super(opts)
    this.maxIter=positive(maxIter)
    this.learningRate=real(learningRate)
    this.l2=l2===0?0:real(l2)
  }
  async fit(X,y) {
    const {x,d,n}=this.train(X)
    const labels=this.encode(y,n), k=this.classes_.length
    const w=this.coef_=new Float32Array(k*d)
    const bias=this.intercept_=new Float64Array(k)
    if(k===2) {
      const a=await (this.backend_==='gpu'?binaryFit:binaryCPU)(x,labels,d,this)
      for(let j=0;j<d;j++) {w[j]=-a[j];w[d+j]=a[j]}
      bias[0]=-a[d]
      bias[1]=a[d]
      return this
    }
    const dw=new Float64Array(k*d), db=new Float64Array(k)
    for(let epoch=0;epoch<this.maxIter;epoch++) {
      const logits=await predictScores(this,x,d,w)
      dw.fill(0)
      db.fill(0)
      for(let i=0;i<n;i++) {
        const row=logits.subarray(i*k,(i+1)*k)
        for(let c=0;c<k;c++) row[c]+=bias[c]
        if(!this.hinge) softmax(row)
        for(let c=0;c<k;c++) {
          const sign=labels[i]===c?1:-1
          const grad=this.hinge ? (sign*row[c]<1?-sign:0) : row[c]-Number(labels[i]===c)
          if(!grad) continue
          db[c]+=grad
          for(let j=0;j<d;j++) dw[c*d+j]+=grad*x[i*d+j]
        }
      }
      const step=this.learningRate/(this.hinge?Math.sqrt(epoch+1):1)
      for(let j=0;j<w.length;j++) w[j]-=step*(dw[j]/n+this.l2*w[j])
      for(let c=0;c<k;c++) bias[c]-=step*db[c]/n
    }
    return this
  }
  async decisionFunction(X) {
    const {x,d,n}=this.query(X), k=this.classes_.length
    const s=await predictScores(this,x,d,this.coef_)
    return Array.from({length:n},(_,i)=>Float64Array.from(this.intercept_,(b,c)=>b+s[i*k+c]))
  }
  async predict(X) {
    const k=this.classes_.length
    const {x,d,n}=this.query(X,false)
    // Both binary solvers store antisymmetric coefficients and intercepts.
    const w=k===2?this.coef_.subarray(d):this.coef_
    const scores=await predictScores(this,x,d,w)
    const labels=new Array(n)
    if(k===2) {
      const bias=this.intercept_[1]
      for(let i=0;i<n;i++) labels[i]=this.classes_[Number(scores[i]+bias>0)]
      return labels
    }
    for(let i=0;i<n;i++){
      let best=0
      for(let j=1;j<k;j++) if(scores[i*k+j]+this.intercept_[j]>scores[i*k+best]+this.intercept_[best]) best=j
      labels[i]=this.classes_[best]
    }
    return labels
  }
}
export class LogisticRegression extends LinearClassifier {
  async predictProba(X) {return (await this.decisionFunction(X)).map(softmax)}
}
export class LinearSVC extends LinearClassifier {
  hinge=true
}
