import {native} from './native.mjs'
import {residuals} from './cpu.mjs'
import {Model,positive,real,targets} from './data.mjs'

function random(seed) {
  return ()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
}

import {grid,grow,evaluate,flatten} from './histogram.mjs'

function value(tree,x,offset) {
  while(Array.isArray(tree)) {
    const v=x[offset+tree[0]]
    const left=tree[4] ? v<tree[1] : v<=tree[1]
    tree=tree[left?2:3]
  }
  return tree
}

class Forest extends Model {
  constructor({maxDepth=10,nEstimators=50,seed=42,...opts}={}) {
    super(opts)
    this.depth=positive(maxDepth)
    this.nEstimators=positive(nEstimators)
    this.seed=seed
  }
  async fit(X,y) {
    const {x,n,d}=this.train(X)
    const labels=this.regression?targets(y,n):this.encode(y,n)
    const k=this.regression?0:this.classes_.length, rng=random(this.seed)
    const m=this.forest&&!this.regression?Math.max(1,Math.floor(Math.sqrt(d))):d
    const features=await grid(x,d,this.backend_)
    this.trees_=Array.from({length:this.forest?this.nEstimators:1},()=>{
      const ids=new Uint32Array(n)
      for(let i=0;i<n;i++) ids[i]=this.forest?Math.floor(rng()*n):i
      return grow(features,labels,ids,this.depth,k,m,rng)
    })
    // Compile the traversal layout as part of fitting. Always replace it
    // after refits, even when the number of estimators did not change.
    this.flat_=flatten(this.trees_)
    return this
  }
  async predict(X) {
    // Compiled traversal validates the input in its SIMD pass.
    const {x,d}=this.query(X,this.backend_==='gpu')
    const v=await evaluate(this,x,d,this.regression?0:this.classes_.length)
    const result=new Array(v.length)
    for(let i=0;i<v.length;i++) result[i]=this.regression?v[i]/this.trees_.length:this.classes_[v[i]]
    return result
  }
}
export class DecisionTreeClassifier extends Forest {}
export class DecisionTreeRegressor extends Forest { regression=true }
export class RandomForestClassifier extends Forest { forest=true }
export class RandomForestRegressor extends Forest { forest=true; regression=true }

const sigmoid=z=>1/(1+Math.exp(-z))
export class GradientBoostingRegressor extends Model {
  constructor({maxDepth=3,nEstimators=50,learningRate=0.1,...opts}={}) {
    super(opts)
    this.depth=positive(maxDepth)
    this.rounds=positive(nEstimators)
    this.rate=real(learningRate)
  }
  async fit(X,y) {
    const {x,d,n}=this.train(X)
    const labels=this.binary?this.encode(y,n):targets(y,n)
    if(this.binary&&this.classes_.length!==2) throw new RangeError('Binary labels required')
    const mean=labels.reduce((a,b)=>a+b,0)/n
    this.base_=this.binary?Math.log(mean/(1-mean)):mean
    const scores=new Float64Array(n).fill(this.base_)
    const ids=new Uint32Array(n)
    for(let i=0;i<n;i++) ids[i]=i
    const rng=random(12)
    const features=await grid(x,d,this.backend_)
    this.trees_=[]
    const nativeLabels=this.backend_==='native'?new Float32Array(labels):null
    const probabilities=this.binary?new Float64Array(n):null
    for(let t=0;t<this.rounds;t++) {
      if(this.binary) for(let i=0;i<n;i++) probabilities[i]=sigmoid(scores[i])
      const predictions=probabilities??scores
      const residual=this.backend_==='native'?native('residual',nativeLabels,1,new Float32Array(predictions)):
        await residuals(labels,predictions)
      const tree=grow(features,residual,ids,this.depth,0,d,rng)
      this.trees_.push(tree)
      for(let i=0;i<n;i++) scores[i]+=this.rate*value(tree,x,i*d)
    }
    this.flat_=flatten(this.trees_)
    return this
  }
  async predict(X) {
    const {x,d}=this.query(X,this.backend_==='gpu')
    const scores=await evaluate(this,x,d)
    const result=new Array(scores.length)
    for(let i=0;i<scores.length;i++) {
      const s=this.base_+this.rate*scores[i]
      result[i]=this.binary?this.classes_[Number(s>0)]:s
    }
    return result
  }
}
export class GradientBoostingClassifier extends GradientBoostingRegressor {binary=true}

// Compact numeric trees from export_boost.py. Never evaluate exported code.
export class BoostedModel extends Model {
  constructor({nFeatures,trees,base,engine,task,backend}) {
    super({backend})
    this.nFeatures_=positive(nFeatures)
    if (!['xgboost','lightgbm','catboost'].includes(engine) ||
        !['binary','regression'].includes(task) || !Array.isArray(trees) ||
        !trees.length || !Number.isFinite(base)) throw new TypeError('Invalid ensemble')
    function check(node,depth=0) {
      if(Number.isFinite(node)) return
      if(depth>64 || !Array.isArray(node) || ![4,5].includes(node.length) ||
          !Number.isInteger(node[0]) || node[0]<0 || node[0]>=nFeatures ||
          !Number.isFinite(node[1])) throw new TypeError('Invalid tree')
      check(node[2],depth+1)
      check(node[3],depth+1)
    }
    trees.forEach(t=>check(t))
    this.trees_=trees
    this.base_=base
    this.engine=engine
    this.task=task
  }
  async predict(X) {
    const {x,d}=this.query(X,this.backend_==='gpu')
    const scores=await evaluate(this,x,d)
    const predictions=new Array(scores.length)
    for(let i=0;i<scores.length;i++) {
      const value=this.base_+scores[i]
      predictions[i]=this.task==='binary'?Number(value>0):value
    }
    return predictions
  }
}
