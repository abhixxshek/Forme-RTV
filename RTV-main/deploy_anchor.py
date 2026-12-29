"""Install the verified local student into the existing Forme runtime."""
from pathlib import Path
import hashlib,json,os

def deploy():
    src=Path(__file__).resolve().parent/'checkpoints/anchor_v1'
    home=Path(os.environ.get('FORME_HOME',Path(__file__).resolve().parents[2]))
    dest=home/'RTV-main/checkpoints/anchor_v1'
    if not (dest.parent/'public_v2/best.pt').is_file():
        raise SystemExit('Prepared mirror not found')
    meta=json.loads((src/'engine.json').read_text())
    artifacts={'candidate.pt':'weights','step.plan':'plan'}
    for file,key in artifacts.items():
        if hashlib.sha256((src/file).read_bytes()).hexdigest()!=meta[key]:
            raise SystemExit('Build TensorRT again before installing this checkpoint.')
    if meta['max_frame_mae']>.02:
        raise SystemExit('TensorRT parity failed')
    dest.mkdir(exist_ok=True)
    for name in (*artifacts,'engine.json'):
        tmp=dest/(name+'.new')
        tmp.write_bytes((src/name).read_bytes())
        tmp.replace(dest/name)
    print('Installed',meta['step'],'at',dest)
if __name__=='__main__':deploy()

