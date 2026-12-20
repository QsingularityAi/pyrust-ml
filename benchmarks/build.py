"""Compatibility entry point. The standalone ML build uses Node and Zig."""
import os
from pathlib import Path
import subprocess
from shutil import which

env = os.environ.copy()
if not env.get('ZIG') and not which('zig'):
    import ziglang
    env['ZIG'] = str(Path(ziglang.__file__).with_name('zig'))
subprocess.run(['node', str((Path(__file__).resolve().parents[1] / 'ml' / 'build.mjs'))], env=env, check=True)
