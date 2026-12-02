"""Run in the official Python 3.11 image without pip or network."""
from pathlib import Path
import os,sys,zipfile,tempfile
root=Path(__file__).resolve().parent.parent
wheels=list((root/'.wheelhouse').glob('*.whl'))
if not wheels:
    raise SystemExit('Fill .wheelhouse with the exact locked Python 3.11 Linux wheels.')
site=Path(tempfile.mkdtemp(prefix='laueforge-wheels-'))
for wheel in wheels:
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            path=Path(item.filename)
            if path.is_absolute() or '..' in path.parts:
                raise SystemExit('Unsafe wheel member.')
        archive.extractall(site)
env=dict(os.environ)
env['PYTHONPATH']=str(site)+os.pathsep+str(root)
env['OPENBLAS_NUM_THREADS']='1'
env['PYTHONDONTWRITEBYTECODE']='1'
if len(sys.argv)<2:
    raise SystemExit('Usage: python3 scripts/offline_env.py script.py [args]')
os.execve(sys.executable,[sys.executable,*sys.argv[1:]],env)
