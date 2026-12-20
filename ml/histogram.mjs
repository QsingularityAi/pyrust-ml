import {native} from './native.mjs'
import {parallelRows,scoreLocal} from './cpu.mjs'
import {run,scoreRows} from './gpu.mjs'
import {argmax} from './data.mjs'

// Shared feature grid. Store actual f32 boundaries so traversal agrees with
// binning even for a sample on a boundary.
const B=128
export async function grid(x,d,backend) {
  const low=new Float64Array(d).fill(Infinity),high=new Float64Array(d).fill(-Infinity)
  for(let i=0;i<x.length;i+=d) for(let j=0;j<d;j++) {
    const v=x[i+j]
    if(v<low[j]) low[j]=v
    if(v>high[j]) high[j]=v
  }
  const cuts=new Float32Array(d*B)
  for(let j=0;j<d;j++) for(let t=0;t<B;t++)
    cuts[j*B+t]=low[j]+(high[j]-low[j])*(t+1)/B
  let bins
  if(backend==='native') bins=native('bins',x,d,cuts)
  else if(backend==='gpu') {
    // Four byte-sized feature bins per mapped word.
    const words=Math.ceil(x.length/4)
    const packed=await run(x,cuts,words,`
      var word=0u;
      for(var lane=0u;lane<4u;lane++){
      let pos=4u*i+lane;
      if(pos>=arrayLength(&x)){break;}
      var lo=0u; var hi=127u;
      let a=pos%${d}u*128u;
      while(lo<hi){
        let m=(lo+hi)/2u;
        if(x[pos]<=p[a+m]){hi=m;}else{lo=m+1u;}
      }
      word|=lo<<(lane*8u);
      }
      out[i]=word;`,words,true)
    bins=new Uint8Array(packed.buffer,0,x.length)
  } else {
    bins=new Uint8Array(x.length)
    const scale=low.map((v,j)=>high[j]>v?B/(high[j]-v):0)
    for(let i=0;i<x.length;i+=d) for(let j=0;j<d;j++){
      const v=x[i+j]
      let t=Math.min(127,Math.floor((v-low[j])*scale[j]))
      while(t>0 && v<=cuts[j*B+t-1]) t--
      while(t<127 && v>cuts[j*B+t]) t++
      bins[i+j]=t
    }
  }
  return {bins,cuts,d,backend}
}

// One reusable histogram per tree. The row permutation is partitioned in
// place. Counts and response sums suffice for both regression and binary Gini.
export function grow({bins,cuts,d,backend},y,ids,depth,k,m,rng) {
  const counts=new Uint32Array(B)
  const sums=new Float64Array(B)
  const classes=k>2?new Float64Array(B*k):null
  const totals=new Float64Array(k),left=new Float64Array(k)
  const features=new Uint32Array(d)
  const accelerated=backend==='native' && k<=2 && ids.length>=512
  const response=accelerated?new Float64Array(y):null
  const scratch=accelerated?new Uint32Array(1+m+ids.length):null
  function node(start,end,levels) {
    const n=end-start
    let sum=0
    totals.fill(0)
    for(let i=start;i<end;i++) {
      const v=y[ids[i]]
      sum+=v
      if(k) totals[v]++
    }
    const leaf=k?argmax(totals):sum/n
    if(!levels||n<2||(k&&totals[leaf]===n)) return leaf
    let split=-1,cut=0,best=classes?totals.reduce((s,v)=>s+v*v,0)/n:sum*sum/n
    for(let j=0;j<d;j++) features[j]=j
    const useNative=accelerated && n>=512
    for(let a=0;a<m;a++) {
      const r=a+Math.floor(rng()*(d-a))
      const j=features[r]
      features[r]=features[a]
      if(useNative) {scratch[1+a]=j; continue}
      counts.fill(0)
      sums.fill(0)
      if(classes) {classes.fill(0);left.fill(0)}
      let lo=B,hi=0
      for(let i=start;i<end;i++) {
        const row=ids[i], bin=bins[row*d+j]
        counts[bin]++
        if(classes) classes[bin*k+y[row]]++
        else sums[bin]+=y[row]
        if(bin<lo) lo=bin
        if(bin>hi) hi=bin
      }
      let l=0,s=0
      for(let h=lo;h<hi;h++) {
        if(!counts[h]) continue
        l+=counts[h]
        let score=0
        if(classes) {
          for(let c=0;c<k;c++) {
            left[c]+=classes[h*k+c]
            score+=left[c]**2/l+(totals[c]-left[c])**2/(n-l)
          }
        } else {
          s+=sums[h]
          score=s*s/l+(sum-s)**2/(n-l)
        }
        if(score>best+1e-12){split=j;cut=h;best=score}
      }
    }
    if(useNative) {
      scratch[0]=m
      scratch.set(ids.subarray(start,end),1+m)
      const choice=native('split',bins,d,response,0,0,scratch.subarray(0,1+m+n))
      split=Math.floor(choice/B)
      cut=choice%B
    }
    if(split<0) return leaf
    let mid=start
    for(let i=start;i<end;i++) if(bins[ids[i]*d+split]<=cut) {
      const t=ids[mid]
      ids[mid++]=ids[i]
      ids[i]=t
    }
    return [split,cuts[split*B+cut],node(start,mid,levels-1),node(mid,end,levels-1)]
  }
  return node(0,ids.length,depth)
}

// Round comparisons to the greatest representable f32 on the left side.
function threshold(t,strict) {
  if(!strict && Math.fround(t)===t) return t
  const f=new Float32Array([t]), u=new Uint32Array(f.buffer)
  if(f[0]>t || (strict&&f[0]===t)) {
    if(f[0]===0) u[0]=0x80000001
    else u[0]+=f[0]>0?-1:1
  }
  return f[0]
}

export function flatten(trees) {
  // Allocate one exact-size typed array. Offsets are element indices.
  function size(t) {
    return typeof t==='number'?4:4+size(t[2])+size(t[3])
  }
  let length=trees.length
  for(const tree of trees) length+=size(tree)
  const p=new Float64Array(length)
  let next=trees.length
  function visit(t) {
    const at=next
    next+=4
    if(typeof t==='number') {
      p[at]=-1
      p[at+1]=t
    } else {
      p[at]=t[0]
      p[at+1]=threshold(t[1],t[4])
      p[at+2]=visit(t[2])
      p[at+3]=visit(t[3])
    }
    return at
  }
  for(let i=0;i<trees.length;i++) p[i]=visit(trees[i])
  return p
}

export async function evaluate(model,x,d,classes=0) {
  const n=x.length/d, k=model.trees_.length
  const p=model.flat_??=flatten(model.trees_)
  if(model.backend_==='native') return native('traverse',x,d,p,k,classes)
  if(model.backend_==='gpu') {
    if(p.length>=2**24 || classes>1024) throw new RangeError('Ensemble exceeds GPU limits')
    return scoreRows(x,new Float32Array(p),n,`
      ${classes?'var votes:array<u32,'+classes+'>;':'var sum=0.0;'}
      for(var t=0u;t<${k}u;t++){
        var h=u32(p[t]);
        while(p[h]>=0.0){
          let j=u32(p[h]);
          h=u32(p[h+select(3u,2u,x[i*${d}u+j]<=p[h+1u])]);
        }
        ${classes?'votes[u32(p[h+1u])]++;':'sum+=p[h+1u];'}
      }
      ${classes?`var best=0u;
        for(var j=1u;j<${classes}u;j++){if(votes[j]>votes[best]){best=j;}}
        out[i]=f32(best);`:'out[i]=sum;'}`)
  }
  if(n>8000 || n*k>48000) {
    const scores=await parallelRows('traverse',x,p,d,k,classes)
    if(scores) return scores
  }
  return scoreLocal(x,p,d,k,classes)
}
