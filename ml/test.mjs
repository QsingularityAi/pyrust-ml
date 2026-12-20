import {NearestCentroid, KMeans} from './index.mjs'

export async function test(backend) {
  function equal(a,b) {
    if (JSON.stringify([...a]) !== JSON.stringify(b)) throw Error(`${a} != ${b}`)
  }
  async function rejects(f) {
    try { await f() } catch { return }
    throw Error('Expected rejection')
  }
  const model = new NearestCentroid({backend})
  await rejects(() => model.predict([[0]]))
  await rejects(() => model.fit([[1],[2,3]], [0,1]))
  await rejects(() => model.fit([[1],[NaN]], [0,1]))
  await rejects(() => model.fit([[1],[2]], [1]))
  await model.fit([[9],[1],[11],[-1]], ['z','a','z','a'])
  equal(await model.predict([[10],[5],[4]]), ['z','a','a'])
  await rejects(() => model.predict([[0,0]]))
  const km = new KMeans({backend, nClusters:2})
  equal(await km.fitPredict([[0,0],[1,1],[9,8],[10,9]]), [0,0,1,1])
  equal(await km.predict([[8,9],[0,0]]), [1,0])
  equal(await km.fitPredict([[1],[1],[1]]), [0,0,0])
  for (const d of [3,4,7,32]) {
    const flat = new Float32Array(131*d)
    for (let i=0; i<131; i++) flat[i*d+d-1] = i%2
    const m = new NearestCentroid({backend,nFeatures:d})
    const labels = Array.from({length:131}, (_,i) => i%2)
    await m.fit(flat,labels)
    equal(await m.predict(flat),labels)
  }

  // Padded tiles, worker scheduling, runtime shader widths and buffer reuse.
  for (const [d,n] of [[5,19],[37,6401],[132,71]]) {
    const m = new NearestCentroid({backend,nFeatures:d})
    const train = Array.from({length:17},(_,i)=>Array(d).fill(i+1))
    await m.fit(train,train.map((_,i)=>i))
    const labels = Array.from({length:n},(_,i)=>i%17)
    const flat = Float32Array.from({length:n*d},(_,i)=>labels[Math.floor(i/d)]+1)
    const other = new Float32Array(n*d).fill(17)
    const [a,b] = await Promise.all([m.predict(flat),m.predict(other)])
    equal(a, labels)
    equal(b, Array(n).fill(16))
    flat.fill(0)
    equal(await m.predict(flat), Array(n).fill(0))
    for (const invalid of [NaN,Infinity,1e30]) {
      flat[flat.length-1] = invalid
      await rejects(()=>m.predict(flat))
    }
  }
  const close = new NearestCentroid({backend})
  await close.fit([[1,0.0001],[1,0]], [0,1])
  equal(await close.predict([[0,0]]), [1])
}
