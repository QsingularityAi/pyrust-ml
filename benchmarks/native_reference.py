"""Optional test bridge, separate from the Node native runtime."""
import json
from pathlib import Path
import subprocess
import numpy as np

def run_native(batch, name, n, m, d, opts, booster=None, matrix=False, backend='native'):
    config = dict(name=name,n=n,m=m,d=d,opts=opts,booster=booster,matrix=matrix,backend=backend)
    runner = (Path(__file__).resolve().parents[1] / 'ml' / 'native_runner.mjs')
    output = subprocess.check_output(['node',str(runner),json.dumps(config)],input=batch)
    fit,pred,values,route = json.loads(output)
    result = (fit,pred,np.asarray(values,dtype=float))
    return (*result,route) if backend=='auto' else result


def run_centers(batch, mode, n, d, k, repeats=1):
    runner = (Path(__file__).resolve().parents[1] / 'ml' / 'native_centers.mjs')
    command = ['node',str(runner),mode,str(n),str(d),str(k),str(repeats)]
    return json.loads(subprocess.check_output(command,input=batch))
