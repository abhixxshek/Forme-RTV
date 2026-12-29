"""Verified chunked installation from official FASHN releases."""
import hashlib, time, concurrent.futures, requests
from pathlib import Path

root = Path(__file__).resolve().parents[1]/'.rtv'/'weights'
def download(repo, name, target):
    url = 'https://huggingface.co/fashn-ai/'+repo+'/resolve/main/'+name
    r = requests.head(url, timeout=30)
    r.raise_for_status()
    target.parent.mkdir(exist_ok=True,parents=True)
    if name == 'config.json':
        r = requests.get(url,timeout=30)
        r.raise_for_status()
        r.json()
        tmp=target.with_suffix('.part')
        tmp.write_bytes(r.content)
        tmp.replace(target)
        return
    size = int(r.headers['x-linked-size'])
    digest = r.headers['x-linked-etag'].strip('"')
    print(name,size,digest,flush=True)
    if target.exists() and hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==digest:
        return
    part = target.with_suffix('.part')
    step = 8*1024**2
    with part.open('a+b') as f:
        f.truncate(size)
    def fetch(start):
        end = min(start+step,size)-1
        for i in range(6):
            try:
                response = requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=55)
                response.raise_for_status()
                if response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}' or len(response.content)!=end-start+1:
                    raise ValueError(response.headers.get('Content-Range'))
                with part.open('r+b') as f:
                    f.seek(start)
                    f.write(response.content)
                return
            except Exception as e:
                print(start,type(e).__name__,str(e)[:80],flush=True)
                if i==5: raise
                time.sleep(2+i)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(fetch,range(0,size,step))):
            if i%10==0: print(name,round(100*min(size,(i+1)*step)/size,1),flush=True)
    with part.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError('Weight hash mismatch')
    part.replace(target)

for repo, files, folder in [('fashn-vton-1.5',['model.safetensors'],root),('DWPose',['yolox_l.onnx','dw-ll_ucoco_384.onnx'],root/'dwpose'),('fashn-human-parser',['config.json','model.safetensors'],root/'parser')]:
    for name in files: download(repo,name,folder/name)
