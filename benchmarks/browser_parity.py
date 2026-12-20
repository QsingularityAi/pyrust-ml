"""Compare the small workloads and large default transforms with a previous ml/ directory."""
import base64
import sys
from pathlib import Path
import json
import subprocess
import numpy as np


def predict():
    # Import the harness from the release being measured, including its server.
    sys.path.insert(0, str(Path(sys.argv[2]).resolve()))
    from harness import session
    x = np.random.default_rng(301).standard_normal((1536, 8), dtype=np.float32)
    x[:, 4] *= 3
    x[:, 5] *= 2
    target = 2*x[:, 0] - x[:, 1] + 0.5*x[:, 2] + 0.1*x[:, 3]
    with session() as (page, handler):
        handler.batch = x.tobytes() + target[:1024].tobytes()
        outputs = page.evaluate("""async () => {
          const ml=await import('./index.mjs')
          const data=new Float32Array(await (await fetch('/batch')).arrayBuffer())
          const X=data.subarray(0,8192),Q=data.subarray(8192,12288)
          const y=data.subarray(12288),labels=y.map(v=>Number(v>0))
          const result={}
          for(const name of ['LinearRegression','LogisticRegression','LinearSVC',
            'DecisionTreeRegressor','GradientBoostingClassifier','GaussianNB']) {
            const opts=name==='DecisionTreeRegressor'?{maxDepth:8}:
              name==='GradientBoostingClassifier'?{nEstimators:20}:{}
            const model=new ml[name]({...opts,nFeatures:8,backend:'auto'})
            await model.fit(X,name==='LinearRegression'||name==='DecisionTreeRegressor'?y:labels)
            result[name]=Array.from(await model.predict(Q))
          }
          return result
        }""")


        data = np.random.default_rng(301).standard_normal((81920, 16), dtype=np.float32)
        data[:, 4] *= 3
        data[:, 5] *= 2
        handler.batch = data.tobytes()
        outputs.update(page.evaluate("""async () => {
          const ml=await import('./index.mjs')
          const data=new Float32Array(await (await fetch('/batch')).arrayBuffer())
          const X=data.subarray(0,65536*16),Q=data.subarray(65536*16)
          const result={}
          for(const name of ['StandardScaler','PCA']) {
            let first
            for(let pass=0;pass<2;pass++) {
              const model=await new ml[name]({backend:'auto',nFeatures:16}).fit(X)
              const rows=await model.transform(Q)
              const width=name==='PCA'?2:16
              if(!Array.isArray(rows)||rows.length!==16384) throw Error('Invalid default output')
              const buffer=rows[0].buffer
              if(first===buffer||buffer.byteLength!==rows.length*width*4) throw Error('Invalid ownership')
              for(let i=0;i<rows.length;i++) {
                const r=rows[i]
                if(!(r instanceof Float32Array)||r.length!==width||
                   r.buffer!==buffer||r.byteOffset!==4*i*width) throw Error('Invalid row layout')
              }
              const bytes=new Uint8Array(buffer)
              if(!first) first=buffer
              else {
                const previous=new Uint8Array(first)
                if(!bytes.every((b,i)=>b===previous[i])) throw Error('Inconsistent refit')
                let s=''
                for(let i=0;i<bytes.length;i+=8192)
                  s+=String.fromCharCode(...bytes.subarray(i,i+8192))
                result[name]=btoa(s)
              }
            }
          }
          return result
        }"""))
        return outputs


def snapshot(path):
    raw = subprocess.check_output([sys.executable, __file__, '--snapshot', str(path)], text=True)
    return json.loads(raw.splitlines()[-1])


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--snapshot':
        print(json.dumps(predict(), allow_nan=False))
    elif len(sys.argv) == 2:
        previous = snapshot(sys.argv[1])
        current = snapshot(Path(__file__).parent)
        for name, values in previous.items():
            if name in ('StandardScaler', 'PCA'):
                before = base64.b64decode(values)
                after = base64.b64decode(current[name])
                assert before == after, name
                print(name, 'bitwise identical default values', len(after)//4)
                continue
            assert len(current[name]) == len(values) == 512
            error = np.abs(np.asarray(values) - current[name])
            tolerance = 1e-6 if name in ('LinearRegression', 'DecisionTreeRegressor') else 0
            print(name, 'exact', int(np.sum(error == 0)), '/ 512, max absolute change', error.max())
            assert error.max() <= tolerance
    else:
        raise SystemExit('Usage: python benchmarks/browser_parity.py /path/to/previous/benchmarks')
