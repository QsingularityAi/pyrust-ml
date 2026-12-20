"""Optional Apple Silicon transform comparison. Python is only the test driver."""
import ctypes as ct
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from harness import session


def timed(call, reps):
    times = []
    for _ in range(14):
        start = perf_counter()
        for _ in range(reps):
            result = call()
        times.append(1000*(perf_counter()-start)/reps)
    return median(times[3:]), result


root = Path(__file__).resolve().parents[1] / 'ml'
rows = []
with tempfile.TemporaryDirectory() as tmp, session() as (page, handler):
    lib = str(Path(tmp)/'transforms.dylib')
    subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math',
                    '-fvisibility=hidden','-dynamiclib',str(root/'native.c'),'-o',lib],check=True)
    fn = ct.CDLL(lib).pyr_transform
    fn.argtypes = [ct.c_void_p,ct.c_size_t]*3+[ct.c_uint,ct.c_void_p,ct.c_size_t]
    fn.restype = ct.c_int
    for n,m,d in [(1024,512,8),(65536,16384,16),(128,37,7)]:
        data = np.random.default_rng(301).standard_normal((n+m,d),dtype=np.float32)
        data[:,4] *= 3
        data[:,5] *= 2
        X,Q = data[:n],data[n:]
        handler.batch = data.tobytes()
        for est in [PCA(n_components=2),StandardScaler()]:
            name = type(est).__name__
            k = 2 if name=='PCA' else 0
            mu,params,expected = page.evaluate("""async ([n,d,name])=>{
                const ml=await import('./index.mjs')
                const a=new Float32Array(await (await fetch('/batch')).arrayBuffer())
                const model=await new ml[name]({backend:'cpu',nFeatures:d}).fit(a.subarray(0,n*d))
                return [Array.from(model.mean_),Array.from(model.components_??model.scale_),
                        Array.from(await model.transformFlat(a.subarray(n*d)))]
            }""",[n,d,name])
            mean = np.array(mu,dtype=np.float64)
            coeff = np.array(params,dtype=np.float32 if k else np.float64)
            args = (Q.ctypes.data,Q.size,mean.ctypes.data,d,coeff.ctypes.data,coeff.size,k)
            def transform():
                out = np.empty((m,k or d),dtype=np.float32)
                if not fn(*args,out.ctypes.data,out.size):
                    raise ValueError('invalid input')
                return out
            est.fit(X)
            reps = 20 if n<=1024 else 3
            sklearn,ref = timed(lambda: est.transform(Q),reps)
            native,out = timed(transform,reps)
            assert np.array_equal(out.ravel(),np.asarray(expected,dtype=np.float32))
            if k:
                out *= np.where((out*ref).sum(axis=0)<0,-1,1)
            error = float(np.abs(out-ref).max())
            assert error<1e-5
            assert not fn(*args,Q.ctypes.data,Q.size)
            assert not fn(*args,out.ctypes.data,out.size-1)
            old = Q[-1,-1]
            Q[-1,-1] = np.nan
            assert not fn(*args,out.ctypes.data,out.size)
            Q[-1,-1] = old
            row = dict(model=name,queries=m,features=d,sklearn=sklearn,native=native,error=error)
            rows.append(row)
            print(row)
(root/'native-results.json').write_text(json.dumps(rows,indent=2)+'\n')
