import {NearestCentroid, PCA, StandardScaler} from '../ml/index.mjs'

const train = [[0, 0], [1, 1], [8, 9], [9, 8]]
const labels = ['small', 'small', 'large', 'large']
const query = [[1, 2], [9, 9]]
const scaler = await new StandardScaler().fit(train)
const scaled = await scaler.transform(train)
const model = await new NearestCentroid().fit(scaled, labels)
console.log(await model.predict(await scaler.transform(query)))

const pca = await new PCA({nComponents: 1}).fit(scaled)
for (const batch of [query, train]) {
  const rows = await pca.transform(await scaler.transform(batch))
  console.log(rows.map(row => row[0]))
}
