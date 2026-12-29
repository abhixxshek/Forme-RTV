from pathlib import Path
import json, msvcrt, os
root = Path(__file__).resolve().parents[1]
folder = root/'RTV-main/checkpoints/author_recurrent_v1'
os.chdir(folder)
def locked(name):
    with open(name,'a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        return False

extended = locked('extended.lock')
print('GPU job active' if locked('job.lock') else 'GPU job inactive')
if extended:
    print('Extended training and TensorRT supervisor active or queued')
meta = json.loads((root/'training-data/seq_full/dataset_info.json').read_text())
print('Preparation |',len(meta['retained']),'retained |',len(meta['skipped']),'skipped | 2136 total')
progress = Path('progress.jsonl').read_text()
for line in reversed(progress.splitlines(keepends=True)):
    if line.endswith('\n'):
        s = json.loads(line)
        print('Training | update',s['step'],'| epoch',s.get('epoch',1),
              '| %.2f seconds | %.2f GB peak allocated' % (s['seconds'],s['peakGB']))
        break
for name in ['train.log','prepare.log','evaluation.log','tensorrt-first.log','tensorrt-five-pass.log',
             root/'tmp/full-job.out',root/'tmp/full-job.err',
             root/'tmp/extended-job.out',root/'tmp/extended-job.err']:
    path = Path(name)
    if path.exists() and path.stat().st_size:
        lines = path.read_text(errors='replace').splitlines()
        if name=='train.log':
            print('Last save |',next((line for line in reversed(lines) if line.startswith('Saved ')),'pending'))
        print(path.name, *lines[-(12 if name=='evaluation.log' or path.name.startswith('tensorrt-') else 1):], sep='\n')
previews = sorted(folder.glob('step-*.jpg'), key=lambda p: int(p.stem.split('-')[-1]))
if previews:
    print('Latest preview', previews[-1])
print('Results in',folder)
