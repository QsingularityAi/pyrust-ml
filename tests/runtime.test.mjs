import test from 'node:test'
import assert from 'node:assert/strict'
import {PCA, StandardScaler} from 'pyrust-ml'
import {test as centers} from '../ml/test.mjs'
import {testMatrix} from '../ml/matrix_test.mjs'
import {testAuto} from '../ml/auto_test.mjs'

test('centroid estimators on WebAssembly', () => centers('cpu'))
test('input shapes and independent outputs', () => testMatrix('cpu'))
test('automatic backend selection', testAuto)
for (const T of [PCA, StandardScaler]) {
  test(T.name + ' repeated transforms use current input and independent writable storage', async () => {
    const d = 16, n = 16384
    const x = Float32Array.from({length: d * n}, (_, i) => Math.sin(i * i / 321))
    const model = await new T({nFeatures: d}).fit(x)
    const before = await model.transform(x)
    x.fill(0)
    const [a, b] = await Promise.all([model.transform(x), model.transform(x)])
    assert.ok(Array.isArray(a))
    assert.notEqual(a[0].buffer, b[0].buffer)
    assert.notEqual(before[0].buffer, a[0].buffer)
    const expected = await model.transformFlat(x)
    for (let i = 0; i < n; i++) {
      const row = a[i]
      assert.ok(row instanceof Float32Array)
      assert.equal(row, a[i])
      for (let j = 0; j < row.length; j++) assert.equal(row[j], expected[i * row.length + j])
    }
    a[0][0] = NaN
    assert.ok(Number.isFinite(b[0][0]))
    x[x.length - 1] = Infinity
    await assert.rejects(model.transform(x), RangeError)
  })
}

test('on-demand array reflection, mutation, clone and eager fallback', async () => {
  const model = await new StandardScaler().fit([[1], [3]])
  const q = new Float32Array(4096).fill(5)
  const rows = await model.transform(q)
  assert.equal(Object.keys(rows).length, q.length)
  assert.equal(Object.getOwnPropertyDescriptor(rows, '1').value, rows[1])
  assert.equal(rows.at(-1)[0], 3)
  delete rows[2]
  assert.equal(2 in rows, false)
  rows[3] = undefined
  assert.equal(rows[3], undefined)
  rows[4] = Float32Array.of(9)
  assert.equal(rows[4][0], 9)
  Object.freeze(rows)
  assert.equal(rows[15][0], 3)
  const eager = structuredClone(await model.transform(q, {output: 'eager'}))
  assert.equal(eager[4000][0], 3)
  assert.equal(eager[4000].buffer, eager[0].buffer)
  assert.equal(structuredClone(await model.transform(q.subarray(1))).length, 4095)
})

test('GaussianNB replaces fitted parameters and validates new queries', async () => {
  const {GaussianNB} = await import('pyrust-ml')
  const model = new GaussianNB()
  const training = [[0], [1], [8], [9]]
  await model.fit(training, ['a', 'a', 'b', 'b'])
  const q = Float32Array.of(0, 9, 1, 8, 9)
  assert.deepEqual(await model.predict(q), ['a', 'b', 'a', 'b', 'b'])
  await model.fit(training, ['b', 'b', 'a', 'a'])
  assert.deepEqual(await model.predict(q), ['b', 'a', 'b', 'a', 'a'])
  q[4] = Infinity
  await assert.rejects(model.predict(q), RangeError)
  await model.fit([[1], [1], [1], [1]], ['b', 'a', 'b', 'a'])
  assert.deepEqual(await model.predict([[1], [1], [1], [1], [1]]), Array(5).fill('a'))
})
