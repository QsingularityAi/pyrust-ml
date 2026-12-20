import * as ml from './index.mjs'
function check(ok) {if(!ok) throw Error('Unexpected model result')}
async function rejects(fn) {
  try {await fn()} catch {return}
  throw Error('Expected an error')
}
export async function test() {
  const x=[[-2,0],[-1,0],[1,0],[2,0],[0,5],[0,6]]
  const y=['a','a','b','b','c','c']
  for(const C of [ml.LogisticRegression,ml.LinearSVC,ml.KNeighborsClassifier,
                  ml.DecisionTreeClassifier,ml.GaussianNB]) {
    const model=new C({nNeighbors:1})
    await rejects(()=>model.predict(x))
    await model.fit(x,y)
    check((await model.predict(x)).join()===y.join())
    await rejects(()=>model.predict([[Infinity,1]]))
    await rejects(()=>model.predict([[1]]))
  }
  const pipe=new ml.Pipeline([new ml.StandardScaler(),new ml.PCA(),new ml.LogisticRegression()])
  await pipe.fit(x,y)
  check((await pipe.predict(x)).join()===y.join())
  await rejects(()=>new ml.GradientBoostingClassifier().fit(x,y))
  await rejects(()=>new ml.LinearRegression().fit([[1],[1]],[0,1]))
  await rejects(()=>new ml.LinearSVC({backend:'bogus'}))
  const h=new ml.AgglomerativeClustering({nClusters:3})
  await h.fit(x)
  check(h.children_.length===5 && new Set(h.labels_).size===3)
  const db=new ml.DBSCAN({eps:1.1,minSamples:2})
  check((await db.fitPredict([[1],[2],[20]])).join()==='0,0,-1')
  for(const backend of ['cpu','gpu']) {
    const km=new ml.KMeans({nClusters:2,init:[[0],[9]],backend})
    await km.fit([[0],[2],[9],[11]])
    const input=new Float32Array([0,9])
    const snapshot=km.prepare(input)
    input.fill(9)
    check((await snapshot.predict()).join()==='0,1')
    check((await km.predict(input)).join()==='1,1')
    check((await snapshot.predict()).join()==='0,1')
    await rejects(()=>km.fit([[0],[NaN]]))
  }
}
