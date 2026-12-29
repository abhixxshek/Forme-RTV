import sys,hashlib,requests,concurrent.futures
from pathlib import Path
root=Path('training-data')/'pretrained'
def get(look):
    repo='loose_ckpts' if look=='dress' else 'rtv_ckpts'
    name=look+'_seq_vmssdp2ta_576'
    url=f'https://huggingface.co/wuzaiqiang/{repo}/resolve/main/{name}/latest_net_G.pth'
    r=requests.head(url,timeout=30)
    r.raise_for_status()
    digest=r.headers['x-linked-etag'].strip('"')
    path=root/name/'latest_net_G.pth'
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    if not path.exists():
        with requests.get(url,stream=True,timeout=180) as src,tmp.open('wb') as f:
            src.raise_for_status()
            for data in src.iter_content(1024*1024):f.write(data)
    with (path if path.exists() else tmp).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(name)
    if not path.exists():tmp.replace(path)
    print(name,digest,flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as p:list(p.map(get,['coat','han','dress']))
