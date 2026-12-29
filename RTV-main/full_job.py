"""Run from the project root with .rtv/Scripts/python.exe. One writer at a time."""
from pathlib import Path
import sys,subprocess,time,json,msvcrt
root=Path(__file__).resolve().parent.parent
data=root/'training-data/seq_full'
out=root/'RTV-main/checkpoints/author_recurrent_v1'
lock=(out/'job.lock').open('a+b')
lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def launch(name,script,*args):
    with (out/(name+'.log')).open('a') as stream:
        proc=subprocess.Popen([sys.executable,'-u','RTV-main/'+script,*args],cwd=root,
                              stdout=stream,stderr=subprocess.STDOUT)
    print(time.ctime(), name,proc.pid,flush=True)
    return proc

def prep(*args):
    return launch('prepare','prepare_take.py','../training-data/take.mp4','../training-data/masks.tar',
                  '../training-data/seq_full','--sequence','--resume','--limit','2136',*args)

def train(*args):
    return launch('train','train_full.py','--steps','240',*args)

def complete():
    meta=json.loads((data/'dataset_info.json').read_text())
    return len(meta['retained'])+len(meta['skipped'])==2136

flag=data/'prep_failed'
if flag.exists():flag.unlink()
p=None if complete() else prep('--gpu-cap','0.22')
t=train('--follow')
if p and p.wait():
    flag.touch()
    print('Retrying preparation separately',flush=True)
    t.wait()
    if prep().wait():raise RuntimeError('Preparation failed, see prepare.log')
    flag.unlink()
    t=train()
elif t.wait():
    print('Retrying training separately',flush=True)
    t=train()
if t.wait() or not complete():raise RuntimeError('Check train.log and prepare.log')
if launch('evaluation','benchmark_recurrent.py').wait():raise RuntimeError('Check evaluation.log')
print('Pass complete',flush=True)
