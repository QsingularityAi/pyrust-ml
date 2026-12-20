"""Run browser tests and compare warm NearestCentroid.predict calls."""
from http.server import ThreadingHTTPServer
from serve import IsolatedHandler
from threading import Thread
from time import perf_counter
from statistics import median
import sys
from native_reference import run_centers
import numpy as np
import sklearn
from sklearn.neighbors import NearestCentroid
from playwright.sync_api import sync_playwright

class Handler(IsolatedHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/batch':
            self.send_response(200)
            self.end_headers()
            self.wfile.write(batch)
        else:
            super().do_GET()

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chromium')
    page = browser.new_page()
    page.goto(f'http://127.0.0.1:{server.server_port}/')
    print('Chromium', browser.version, 'sklearn', sklearn.__version__)
    print('cores, isolated', page.evaluate('[navigator.hardwareConcurrency,crossOriginIsolated]'))
    backends = ['cpu']
    info = page.evaluate("""async () => {
      const a = await navigator.gpu?.requestAdapter()
      return a && [a.info.vendor, a.info.architecture, a.info.isFallbackAdapter]
    }""")
    print('GPU adapter', info)
    if info:
        backends.append('gpu')
    page.wait_for_function("document.querySelector('output').value.includes('960 samples')")
    page.locator('canvas').click()
    page.wait_for_function("document.querySelector('output').value.includes('961 samples')")
    page.select_option('#count', '3')
    page.click('button')
    page.wait_for_function("document.querySelector('output').value.includes('960 samples')")
    for backend in backends:
        page.select_option('#engine', backend)
        page.wait_for_function("!document.querySelector('output').value.includes('Fitting')")
        print(page.locator('output').inner_text())
        page.wait_for_function("b => document.querySelector('output').value.includes(b)", arg=backend.upper())
        page.evaluate("async b => (await import('./test.mjs')).test(b)", backend)
        print(backend, 'tests passed')
    rng = np.random.default_rng(21)
    for n, d, k in [(1024, 8, 4), (65536, 32, 16), (65536, 64, 64), (262144, 64, 64)]:
        train = rng.standard_normal((4*k,d), dtype=np.float32)
        x = rng.standard_normal((n,d), dtype=np.float32)
        model = NearestCentroid().fit(train, np.arange(4*k)%k)
        y = model.predict(x)
        batch = train.tobytes() + x.tobytes() + y.astype(np.float32).tobytes()
        repeats = 30 if n == 1024 else 1
        times = []
        for _ in range(11):
            start = perf_counter()
            for _ in range(repeats):
                model.predict(x)
            times.append((perf_counter()-start)*1000/repeats)
        print(n,d,k, 'sklearn ms', round(median(times[2:]),3))
        for backend in backends+(['native'] if '--native' in sys.argv else []):
            if backend=='native':
                result = run_centers(batch,'centroid',n,d,k,repeats)
            else:
                result = page.evaluate("""async ([backend,n,d,k,repeats]) => {
              const {NearestCentroid} = await import('./index.mjs')
              const data = new Float32Array(await (await fetch('/batch')).arrayBuffer())
              const model = new NearestCentroid({backend,nFeatures:d})
              await model.fit(data.subarray(0,4*k*d), Array.from({length:4*k},(_,i)=>i%k))
              const x = data.subarray(4*k*d, -n), ref = data.subarray(-n)
              const times = []
              let y
              for (let i=0; i<11; i++) {
                const start = performance.now()
                for (let j=0;j<repeats;j++) y = await model.predict(x)
                if (i >= 2) times.push((performance.now()-start)/repeats)
              }
              if (model.backend_ !== backend || y.length !== n) throw Error('Unexpected prediction path or length')
              return {ms:times.sort((a,b)=>a-b)[4], mismatches:y.flatMap((v,i)=>v!==ref[i]?[[i,v]]:[])}
            }""", [backend,n,d,k,repeats])
            print(backend, result)
            for i, predicted in result['mismatches']:
                distances = np.sum((model.centroids_.astype(float)-x[i])**2, axis=1)
                print('squared distances', distances[y[i]], distances[predicted])
                np.testing.assert_allclose(distances[predicted], distances.min(), rtol=2e-6)
    browser.close()
server.shutdown()
