import {configure} from './auto.mjs'
export {DenseMatrix} from './data.mjs'
import {native} from './native.mjs'
import {nativeLloyd} from './native.mjs'
import {assign} from './backend.mjs'

import {lloydWorkspace} from './cpu.mjs'

import {matrix} from './data.mjs'
export * from './linear.mjs'
export * from './trees.mjs'
export * from './neighbors.mjs'
export * from './pipeline.mjs'

function means(x, d, labels, k, previous) {
  const counts = new Uint32Array(k)
  const sums = new Float64Array(k*d)
  for (let i = 0; i < labels.length; i++) {
    const b = labels[i]
    counts[b]++
    for (let j = 0; j < d; j++) sums[b*d+j] += x[i*d+j]
  }
  const centers = new Float32Array(k*d)
  for (let i = 0; i < centers.length; i++) {
    const count = counts[Math.floor(i/d)]
    centers[i] = count ? sums[i]/count : previous[i]
  }
  return centers
}

class Estimator {
  constructor({backend = 'auto', nFeatures} = {}) {
    configure(this,backend)
    this.nFeatures = nFeatures
  }
  // Take a private immutable snapshot for repeated inference on fixed queries.
  prepare(X) {
    if (!this.centers_) throw new Error('Call fit first')
    const {x,d}=matrix(X,this.nFeatures_)
    const snapshot=x.slice(), token=Symbol()
    return {predict:async ()=>{
      if (this.nFeatures_!==d) throw new RangeError('Feature count changed')
      return this._predict(snapshot,d,token)
    }}
  }
  async predict(X) {
    if (!this.centers_) throw new Error('Call fit first')
    const {x, d} = matrix(X, this.nFeatures_, false)
    return this._predict(x,d)
  }
  async _predict(x,d,token) {
    const ids = await assign(this, x, this.centers_, d, token, this.radius_)
    if (!this.classes_) return ids
    const result = new Array(ids.length)
    for (let i = 0; i < ids.length; i++) result[i] = this.classes_[ids[i]]
    return result
  }
}

export class NearestCentroid extends Estimator {
  async fit(X, y) {
    const {x, d, n} = matrix(X, this.nFeatures)
    if (y?.length !== n) throw new RangeError('Expected one label per row')
    const classes = [...new Set(y)]
    if (classes.length < 2 || !classes.every(v => typeof v === typeof y[0] &&
        (typeof v === 'string' || Number.isFinite(v))))
      throw new TypeError('Expected at least two numeric or string classes')
    if (typeof y[0] === 'number') classes.sort((a,b) => a-b)
    else classes.sort()
    const lookup = new Map(classes.map((v,i) => [v,i]))
    const ids=Uint32Array.from(y,v=>lookup.get(v))
    this.centers_=this.backend==='native'?native('update',x,d,ids,classes.length,0,
      new Float32Array(classes.length*d)):means(x,d,ids,classes.length)
    if(this.backend==='native') this.backend_='native'
    this.classes_ = classes
    this.nFeatures_ = d
    return this
  }
}

export class KMeans extends Estimator {
  constructor({nClusters = 8, maxIter = 100, init, ...options} = {}) {
    super(options)
    if (![nClusters,maxIter].every(v => Number.isSafeInteger(v) && v > 0))
      throw new RangeError('Expected positive integer nClusters and maxIter')
    this.init = init
    this.nClusters = nClusters
    this.maxIter = maxIter
  }
  async fit(X) {
    const {x,d,n} = matrix(X,this.nFeatures,false)
    const k = this.nClusters
    if (k > n) throw new RangeError('More clusters than samples')
    const init = this.init == null ? null : matrix(this.init,d).x
    if (init && init.length!==k*d) throw new RangeError('Expected one initial center per cluster')
    const work = this.backend==='native'?nativeLloyd(x,d,k,init):await lloydWorkspace(x,d,k,init)
    const token = Symbol()
    try {
      let radius=work.radius()
      let labels = await assign(this,x,work.centers,d,token,radius)
      for (let iter=1; iter<=this.maxIter; iter++) {
        work.update(labels)
        radius=work.radius()
        const updated = await assign(this,x,work.centers,d,token,radius)
        this.n_iter_ = iter
        let i=0
        while (i<n && updated[i]===labels[i]) i++
        if (i===n) break
        labels=updated
      }
      this.radius_=radius
      this.centers_=work.centers.slice()
      this.nFeatures_=d
      this.labels_=labels
      return this
    } finally {
      work.release()
    }
  }
  async fitPredict(X) {
    return (await this.fit(X)).labels_
  }
}
export {importBooster} from './importer.mjs'
