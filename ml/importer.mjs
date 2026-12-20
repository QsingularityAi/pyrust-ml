// Numeric, single-output native model readers. Exclude unsupported objectives
// and categorical splits instead of silently changing their semantics.
import {BoostedModel} from './trees.mjs'

function requireShape(ok) {
  if(!ok) throw new TypeError('Unsupported or malformed numeric booster')
}

function xgb(raw,task) {
  const {gradient_booster:g,learner_model_param:params,objective}=raw.learner
  requireShape(g.name==='gbtree' && Number(params.num_target??1)===1 &&
    objective.name===(task==='binary'?'binary:logistic':'reg:squarederror'))
  const intercept=Number(String(params.base_score).replace(/[\[\]]/g,''))
  const base=task==='binary'?Math.log(intercept/(1-intercept)):intercept
  const trees=g.model.trees.map(t=>{
    const seen=new Set()
    function node(i,level) {
      requireShape(level<=64 && Number.isInteger(i)&&i>=0&&i<t.left_children.length&&!seen.has(i))
      seen.add(i)
      if(t.left_children[i]===-1) return t.split_conditions[i]
      requireShape(!t.split_type?.[i])
      return [t.split_indices[i],Math.fround(t.split_conditions[i]),
        node(t.left_children[i],level+1),node(t.right_children[i],level+1),true]
    }
    return node(0,0)
  })
  return {base,trees,nFeatures:Number(params.num_feature)}
}

function cat(raw,task) {
  const [scale,bias]=raw.scale_and_bias
  const loss=raw.model_info?.params?.loss_function?.type
  requireShape(bias.length===1 && !raw.features_info.categorical_features?.length &&
    loss===(task==='binary'?'Logloss':'RMSE'))
  const trees=raw.oblivious_trees.map(t=>{
    const splits=t.splits??[]
    requireShape(splits.length<=16&&t.leaf_values.length===2**splits.length)
    function node(depth,index) {
      if(depth===splits.length) return scale*t.leaf_values[index]
      const s=splits[depth]
      requireShape(s.split_type==='FloatFeature')
      return [s.float_feature_index,Math.fround(s.border),node(depth+1,index),
        node(depth+1,index+(1<<depth))]
    }
    return node(0,0)
  })
  return {base:bias[0],trees,nFeatures:raw.features_info.float_features.length}
}

function light(raw,task) {
  const valid=objective=>requireShape(task==='binary'?/^binary( sigmoid:1(\.0+)?)?$/.test(objective):objective==='regression')
  if(typeof raw!=='string') {
    valid(raw.objective)
    requireShape(!raw.average_output)
    function node(t,level) {
      if('leaf_value' in t) return t.leaf_value
      requireShape(level<=64 && t.decision_type==='<=')
      return [t.split_feature,t.threshold,node(t.left_child,level+1),node(t.right_child,level+1)]
    }
    return {base:0,nFeatures:raw.max_feature_idx+1,trees:raw.tree_info.map(t=>node(t.tree_structure,0))}
  }
  const blocks=raw.split(/^Tree=\d+\r?$/m)
  const fields=s=>Object.fromEntries(s.split(/\r?\n/).filter(l=>l.includes('=')).map(l=>l.split('=')))
  const head=fields(blocks.shift())
  valid(head.objective)
  requireShape(!/^average_output\r?$/m.test(raw))
  const trees=blocks.map(block=>{
    const t=fields(block)
    const numbers=key=>t[key].trim().split(/\s+/).map(Number)
    const values=numbers('leaf_value')
    if(values.length===1) return values[0]
    const a=numbers('left_child'),b=numbers('right_child'),feature=numbers('split_feature')
    const cut=numbers('threshold'),kind=numbers('decision_type'),seen=new Set()
    function node(i,level) {
      if(i<0) return values[~i]
      requireShape(level<=64&&i<a.length&&!seen.has(i)&&!(kind[i]&1))
      seen.add(i)
      return [feature[i],cut[i],node(a[i],level+1),node(b[i],level+1)]
    }
    return node(0,0)
  })
  return {base:0,nFeatures:Number(head.max_feature_idx)+1,trees}
}

export function importBooster(engine,raw,{task='binary',backend='auto'}={}) {
  const parse={xgboost:xgb,catboost:cat,lightgbm:light}[engine]
  requireShape(typeof parse==='function' && ['binary','regression'].includes(task))
  if(typeof raw==='string' && raw.trimStart().startsWith('{')) raw=JSON.parse(raw)
  return new BoostedModel({...parse(raw,task),engine,task,backend})
}
