import {nativeAvailable} from './native.mjs'

// Cost crossovers from the previous Apple Silicon profiles. No timing or
// output from the current query is used to choose an implementation.
export function selectBackend(name,phase,n,d,model,cap) {
  const size=n*d, fit=phase==='fit'
  const centers=model.nClusters??(model.centers_?.length/d)
  const trees=model.trees_?.length??model.nEstimators
  if(cap.gpu && size<=2**24) {
    if(fit) {
      if(name==='AgglomerativeClustering' && n>=2048) return 'gpu'
      if(name==='DBSCAN' && n>=4096) return 'gpu'
      if((name==='LogisticRegression'||name==='LinearSVC') &&
          size>=131072 && d<=128 && model.maxIter>=10) return 'gpu'
      // Grid construction on GPU uses exactly the same float32 cut points.
      if(!cap.native && size>=262144 && name.startsWith('DecisionTree')) return 'gpu'
    } else {
      if(name==='RandomForestClassifier' && n*trees>=180000 &&
         model.classes_?.length<=1024 && !cap.native) return 'gpu'
      if(name.startsWith('KNeighbors') && !cap.parallel && !cap.native &&
         model.k<=128 && size*model.y_?.length>=16000000) return 'gpu'
    }
    if(name==='KMeans'||name==='NearestCentroid') {
      if(name==='NearestCentroid' && fit) return cap.native?'native':'cpu'
      const work=size*centers
      if(work>=8e6 && !cap.parallel && !cap.native) return 'gpu'
      if(work>=5e8 && (!fit || centers>=128) && !model.radius_) return 'gpu'
    }
  }
  if(cap.native) {
    // A small classification forest samples very few features per node.
    // Avoid the native boundary per split, then predict via compiled traversal.
    if(fit && size<=32768 && name==='RandomForestClassifier') return 'cpu'
    return 'native'
  }
  return 'cpu'
}

function choose(model,phase,X) {
  const data=X?.values instanceof Float32Array?X.values:X
  const d=(phase==='fit'?model.nFeatures:model.nFeatures_)??X?.shape?.[1]??X?.[0]?.length
  const n=data instanceof Float32Array?data.length/d:X?.length
  const shared=typeof SharedArrayBuffer!=='undefined' && data?.buffer instanceof SharedArrayBuffer
  return selectBackend(model.constructor.name,phase,n,d,model,{
    native:!shared && nativeAvailable(),
    gpu:!!globalThis.navigator?.gpu,
    parallel:!!globalThis.crossOriginIsolated && globalThis.navigator?.hardwareConcurrency>1
  })
}

async function dispatch(model,method,phase,args) {
  let backend=choose(model,phase,args[0])
  for(;;) {
    // Each invocation sees a stable backend, even when a second query
    // chooses another one while this call awaits GPU readback.
    const local=Object.assign(Object.create(Object.getPrototypeOf(model)),model)
    local.backend=local.backend_=backend
    let output
    try {
      output=await method.apply(local,args)
    } catch(error) {
      // Retry GPU availability/driver failures without exposing a partial fit.
      // Validation and invalid dimensions must propagate to the caller.
      if(backend!=='gpu'||error instanceof TypeError||
          (error instanceof RangeError && !/WebGPU|GPU limits|batch too large/i.test(error.message))) throw error
      backend='cpu'
      continue
    }
    if(phase==='fit') {
      local.backend='auto'
      Object.assign(model,local)
      model.fitBackend_=backend
      model.predictBackend_=undefined
    } else {
      if(local.flat_ && !model.flat_ && model.trees_===local.trees_) model.flat_=local.flat_
      model.predictBackend_=backend
    }
    model.backend_=backend
    return output===local?model:output
  }
}

// Wrap only the operations that perform work. prepare(), fitPredict(),
// transformInto() and predictProba() delegate to the same dispatch points.
export function configure(model,backend) {
  if(!['cpu','auto','gpu','native'].includes(backend)) throw new TypeError('Unknown backend')
  model.backend=backend
  model.backend_=backend==='auto'?undefined:backend
  if(backend!=='auto') return
  for(const key of ['fit',model._predict?'_predict':'predict','_transform','decisionFunction']) {
    const method=model[key]
    if(typeof method!=='function') continue
    const phase=key==='fit'?'fit':'predict'
    Object.defineProperty(model,key,{configurable:true,writable:true,value:function(...args) {
      return dispatch(this,method,phase,args)
    }})
  }
}
