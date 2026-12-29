from public_clips import Remote,zipfile,ThreadPoolExecutor,Path
import threading
local=threading.local()
def fetch(job):
    corpus,key,source,dest=job
    if getattr(local,'corpus',None)!=corpus:
        local.remote=Remote(corpus)
        local.archive=zipfile.ZipFile(local.remote)
        local.corpus=corpus
    z=local.archive
    info=z.getinfo(source)
    out=Path('training-data/expand')/key/dest
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.stat().st_size==info.file_size:return
    local.remote.extra=info.compress_size+512
    data=z.read(info)
    out.write_bytes(data)
    print(key,dest,len(data),flush=True)
jobs=[]
for e,v in zip(['00000','00005','00007','00008','00011','00013','00014','00015','00017','00018'],['1000933','1000960','1000968','1001003','1001005','1001006','1001008','1008278','1009776','']):
    for name,dest in [('garment.png','ref.png'),('video_0.mp4','raw.mp4')]:
        jobs.append(('eevee',e,'upper_body/'+e+'/'+name,dest))
    if v:
        jobs.extend([('vivid',v,'ViViD/upper_body/images/'+v+'_in_xl.jpg','ref.jpg'),('vivid',v,'ViViD/upper_body/videos/'+v+'_detail.mp4','raw.mp4')])
with ThreadPoolExecutor(5) as pool:
    tasks=[pool.submit(fetch,j) for j in jobs]
    for t in tasks:t.result()
