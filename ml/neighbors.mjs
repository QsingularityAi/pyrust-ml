import {native} from './native.mjs'
import {Model,positive,real,targets,argmax} from './data.mjs'
import {run,reduce,scoreRows} from './gpu.mjs'
import {scoreLocal,inspect,pairwise,topK,spanningTree,radiusGraph} from './cpu.mjs'

// Fixed subscripts let small top-k sets stay in registers. Walk backwards
// so each slot reads its predecessor before the latter can be overwritten.
function insertNeighbor(k,small) {
  if(small && k<=8) {
    let code=`if(s>=best[${k-1}]){continue;}\n`
    for(let h=k-1;h>0;h--) code+=`
      if(s<best[${h-1}]) {
        best[${h}]=best[${h-1}]; ids[${h}]=ids[${h-1}];
      } else if(s<best[${h}]) {best[${h}]=s;ids[${h}]=j;}`
    return code+'if(s<best[0]){best[0]=s;ids[0]=j;}'
  }
  return `
      var h=${k-1}u;
      if(s>=best[h]){continue;}
      while(h>0u && s<best[h-1u]){
        best[h]=best[h-1u];ids[h]=ids[h-1u];h--;
      }
      best[h]=s;ids[h]=j;`
}

async function gpuNeighbors(x,train,d,k) {
  const n=x.length/d,m=train.length/d
  if(k>128) throw RangeError('WebGPU KNN supports up to 128 neighbors')
  // Split the training set into contiguous ranges, preserving first-index ties.
  const parts=Math.max(1,Math.min(32,Math.floor(m/128),Math.floor(m/k),Math.ceil(32768/n)))
  const ids=await run(x,train,n*parts*k,`
    let row=i/${parts}u;
    let part=i%${parts}u;
    var best:array<f32,${k}>;
    var ids:array<u32,${k}>;
    for(var h=0u;h<${k}u;h++){best[h]=3.4e38;}
    for(var j=part*${m}u/${parts}u;j<(part+1u)*${m}u/${parts}u;j++){
      var s=0.0;
      for(var t=0u;t<${d}u;t++){
        let delta=x[row*${d}u+t]-p[j*${d}u+t];s+=delta*delta;
      }
      ${insertNeighbor(k,m<=2048)}
    }
    for(var h=0u;h<${k}u;h++){out[i*${k}u+h]=ids[h];}`,n*parts,true)
  if(parts===1) return ids
  const result=new Uint32Array(n*k), best=new Float64Array(k)
  for(let i=0;i<n;i++) {
    best.fill(Infinity)
    for(let j=i*k*parts;j<(i+1)*k*parts;j++){
      const b=ids[j]
      let s=0
      for(let t=0;t<d;t++) s+=(x[i*d+t]-train[b*d+t])**2
      let h=k-1
      if(s>=best[h]) continue
      while(h>0&&s<best[h-1]){best[h]=best[h-1];result[i*k+h]=result[i*k+h-1];h--}
      best[h]=s
      result[i*k+h]=b
    }
  }
  return result
}

export class KNeighborsClassifier extends Model {
  constructor({nNeighbors=5,...opts}={}) {
    super(opts)
    this.k=positive(nNeighbors)
  }
  async fit(X,y) {
    const {x,n,d}=this.train(X,false)
    if(this.k>n) throw new RangeError('Too many neighbors')
    this.y_=this.regression?targets(y,n):this.encode(y,n)
    this.x_=this.backend_==='native'?native('copy',x,d):await inspect(x,d,'copy')
    return this
  }
  async predict(X) {
    const {x,n,d}=this.query(X), m=this.y_.length
    const k=this.k
    const ids=this.backend_==='native'?native('knn',x,d,this.x_,k):this.backend_==='gpu'?await gpuNeighbors(x,this.x_,d,k):await topK(x,this.x_,d,k)
    const result=new Array(n)
    const votes=new Uint32Array(this.classes_?.length||0)
    for(let i=0;i<n;i++) {
      if(this.regression) {
        let total=0
        for(let j=0;j<k;j++) total+=this.y_[ids[i*k+j]]
        result[i]=total/k
      } else {
        votes.fill(0)
        for(let j=0;j<k;j++) votes[this.y_[ids[i*k+j]]]++
        result[i]=this.classes_[argmax(votes)]
      }
    }
    return result
  }
}
export class KNeighborsRegressor extends KNeighborsClassifier {regression=true}

export class GaussianNB extends Model {
  async fit(X,y) {
    const {x,n,d}=this.train(X)
    const labels=this.encode(y,n), k=this.classes_.length
    const counts=new Uint32Array(k)
    const means=this.theta_=new Float64Array(k*d)
    const variance=this.var_=new Float64Array(k*d)
    if(this.backend_==='native') {
      const stats=native('gaussian',x,d,labels,k)
      means.set(stats.subarray(0,k*d))
      variance.set(stats.subarray(k*d,2*k*d))
      counts.set(stats.subarray(2*k*d))
    } else if(this.backend_==='gpu') {
      for(const c of labels) counts[c]++
      const params=new Float32Array(n+k*d)
      params.set(labels)
      const sums=await reduce(x,params,n,k*d,`
        if(u32(p[row])==h/${d}u){sum+=x[row*${d}u+h%${d}u];}`)
      for(let j=0;j<k*d;j++) means[j]=sums[j]/counts[Math.floor(j/d)]
      params.set(means,n)
      variance.set(await reduce(x,params,n,k*d,`
        if(u32(p[row])==h/${d}u){
          let v=x[row*${d}u+h%${d}u]-p[${n}u+h];sum+=v*v;
        }`))
    } else for(let i=0;i<n;i++) {
      const c=labels[i]
      counts[c]++
      for(let j=0;j<d;j++) {
        const h=c*d+j, delta=x[i*d+j]-means[h]
        means[h]+=delta/counts[c]
        variance[h]+=delta*(x[i*d+j]-means[h])
      }
    }
    for(let j=0;j<k*d;j++) variance[j]=variance[j]/counts[Math.floor(j/d)]+1e-9
    this.prior_=Float64Array.from(counts,c=>Math.log(c/n))
    // Pack the fitted log constants, means and half-precisions once.
    // Refit replaces the entire buffer so in-flight queries keep their snapshot.
    const params=this.params_=new Float32Array(k+2*k*d)
    params.set(this.theta_,k)
    for(let c=0;c<k;c++) {
      let base=this.prior_[c]
      for(let j=0;j<d;j++){
        const v=this.var_[c*d+j]
        base-=0.5*Math.log(v)
        params[k+k*d+c*d+j]=0.5/v
      }
      params[c]=base
    }
    return this
  }
  async predict(X) {
    // The addon validates every feature with SIMD before scoring.
    const {x,n,d}=this.query(X,this.backend_!=='native')
    const k=this.classes_.length, params=this.params_
    let ids
    if(this.backend_==='native') ids=native('bayes',x,d,params,k)
    else if(this.backend_==='gpu') {
      ids=await scoreRows(x,params,n,`
        var best=-3.4e38;
        var id=0u;
        for(var c=0u;c<${k}u;c++){
          var s=p[c];
          for(var j=0u;j<${d}u;j++){
            let h=${k}u+c*${d}u+j;
            let v=x[i*${d}u+j]-p[h];
            s-=v*v*p[h+${k*d}u];
          }
          if(s>best){best=s;id=c;}
        }
        out[i]=f32(id);`)
    } else ids=await scoreLocal(x,params,d,k)
    const result=new Array(n)
    for(let i=0;i<n;i++) result[i]=this.classes_[ids[i]]
    return result
  }
}

class Clustering extends Model {
  async fitPredict(X) { return (await this.fit(X)).labels_ }
}

export class DBSCAN extends Clustering {
  constructor({eps=0.5,minSamples=5,...opts}={}) {
    super(opts)
    this.eps=real(eps)
    this.minSamples=positive(minSamples)
  }
  async fit(X) {
    const {x,d,n}=this.train(X)
    if(this.backend_==='native' && n<=16384) {
      this.labels_=native('dbscan',x,d,x,Math.min(n+1,this.minSamples),this.eps**2)
      return this
    }
    // Store sparse neighborhoods; each block holds at most ~4 MiB of scores.
    const step=Math.max(1,Math.floor(1048576/n)), near=[]
    if(this.backend_==='gpu' || n<=16384) {
      const words=Math.ceil(n/32)
      const rows=this.backend_==='gpu'?Math.max(1,Math.floor(4194304/words)):n
      for(let a=0;a<n;a+=rows){
        const count=Math.min(rows,n-a)
        const bits=this.backend_==='cpu'?await radiusGraph(x,d,this.eps):await run(x,new Float32Array([this.eps**2]),count*words,`
          let row=i/${words}u+${a}u;
          let start=i%${words}u*32u;
          var mask=0u;
          for(var j=start;j<min(start+32u,${n}u);j++){
            var s=0.0;
            for(var t=0u;t<${d}u;t++){
              let v=x[row*${d}u+t]-x[j*${d}u+t];s+=v*v;
            }
            if(s<=p[0]){mask|=1u<<(j-start);}
          }
          out[i]=mask;`,count*words,true)
        for(let i=0;i<count;i++) {
          // Size the typed neighborhood exactly, avoiding boxed index arrays.
          let size=0
          for(let j=0;j<words;j++) {
            let b=bits[i*words+j]
            b-=b>>>1 & 0x55555555
            b=(b&0x33333333)+((b>>>2)&0x33333333)
            size+=Math.imul((b+(b>>>4))&0x0f0f0f0f,0x01010101)>>>24
          }
          const row=new Uint32Array(size)
          let pos=0
          for(let j=0;j<words;j++) {
            let mask=bits[i*words+j]
            while(mask){row[pos++]=j*32+31-Math.clz32(mask&-mask);mask&=mask-1}
          }
          near.push(row)
        }
      }
    } else for(let i=0;i<n;i+=step) {
      const query=x.subarray(i*d,(i+step)*d)
      const scores=this.backend_==='native'?native('distances',query,d,x,n):await pairwise(query,x,d)
      for(let h=0;h<scores.length;h+=n) {
        const row=[]
        for(let j=0;j<n;j++) if(scores[h+j]<=this.eps**2) row.push(j)
        near.push(Uint32Array.from(row))
      }
    }
    const labels=this.labels_=new Int32Array(n).fill(-1)
    let cluster=0
    for(let i=0;i<n;i++) {
      if(labels[i]!==-1 || near[i].length<this.minSamples) continue
      const stack=[i]
      labels[i]=cluster
      while(stack.length) {
        for(const j of near[stack.pop()]) if(labels[j]===-1) {
          labels[j]=cluster
          if(near[j].length>=this.minSamples) stack.push(j)
        }
      }
      cluster++
    }
    return this
  }
}

export class AgglomerativeClustering extends Clustering {
  constructor({nClusters=2,linkage='single',...opts}={}) {
    super(opts)
    if(linkage!=='single') throw new Error('Only single linkage is supported')
    this.k=positive(nClusters)
  }
  async fit(X) {
    const {x,d,n}=this.train(X)
    if(this.k>n) throw new RangeError('More clusters than samples')
    let edges
    if(this.backend_==='native') {
      const raw=native('mst',x,d)
      const ids=new Uint32Array(raw.buffer,0,2*n)
      edges=Array.from({length:n-1},(_,i)=>[ids[2*i],ids[2*i+1],Math.sqrt(raw[2*n+i])])
    } else edges=this.backend_==='gpu'?await gpuMST(x,n,d):await spanningTree(x,d)
    edges.sort((a,b)=>a[2]-b[2])
    this.distances_=edges.map(e=>e[2])
    this.children_=[]
    const parent=Uint32Array.from({length:n},(_,i)=>i), node=parent.slice()
    function root(i) {
      while(parent[i]!==i) i=parent[i]=parent[parent[i]]
      return i
    }
    for(let i=0;i<n;i++) {
      if(i===n-this.k) {
        const map=new Map()
        this.labels_=Int32Array.from(parent,(_,j)=>{
          const r=root(j)
          if(!map.has(r)) map.set(r,map.size)
          return map.get(r)
        })
      }
      if(i===n-1) break
      const a=root(edges[i][0]),b=root(edges[i][1])
      this.children_.push([node[a],node[b]])
      node[a]=n+i
      parent[b]=a
    }
    return this
  }
}

// Boruvka: each row finds its nearest point outside its current component.
// The CPU chooses the lightest outgoing edge for each component and merges.
async function gpuMST(x,n,d) {
  const parent=Uint32Array.from({length:n},(_,i)=>i)
  const edges=[]
  function root(i) {
    while(parent[i]!==i) i=parent[i]=parent[parent[i]]
    return i
  }
  while(edges.length<n-1) {
    for(let i=0;i<n;i++) parent[i]=root(i)
    const ids=await run(x,Float32Array.from(parent),n,`
      var best=3.4e38;
      var id=0u;
      for(var j=0u;j<${n}u;j++){
        if(p[i]==p[j]){continue;}
        var s=0.0;
        for(var h=0u;h<${d}u;h++){
          let v=x[i*${d}u+h]-x[j*${d}u+h];s+=v*v;
        }
        if(s<best){best=s;id=j;}
      }
      out[i]=id;`,n,true)
    const choices=new Map()
    for(let i=0;i<n;i++){
      const j=ids[i]
      let s=0
      for(let h=0;h<d;h++) s+=(x[i*d+h]-x[j*d+h])**2
      const r=parent[i]
      if(!choices.has(r)||choices.get(r)[2]>s) choices.set(r,[i,j,s])
    }
    const before=edges.length
    for(const [a,b,s] of choices.values()) {
      const i=root(a),j=root(b)
      if(i!==j){parent[i]=j;edges.push([a,b,Math.sqrt(s)])}
    }
    if(edges.length===before) throw Error('MST merge did not make progress')
  }
  return edges
}
