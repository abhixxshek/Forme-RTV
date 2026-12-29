from public_clips import *
def fetch(item):
 name,number=item
 r=Remote(name)
 with zipfile.ZipFile(r) as z:
    if name=='eevee':
        keys=['upper_body/'+number+'/'+f for f in ('garment.png','garment_detail.png','garment_mask.png','video_0.mp4','video_0_mask.mp4','video_0_densepose.mp4')]
    else:
        keys=['ViViD/upper_body/train_pairs.txt']+[k for k in z.namelist() if k.startswith('ViViD/upper_body/') and '/'+number+'_' in k]
    for key in keys:
        info=z.getinfo(key)
        if info.file_size>60000000:raise ValueError(key)
        dest=r.dst/number/(key.split('/')[-2]+'_'+Path(key).name if name=='vivid' else Path(key).name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and dest.stat().st_size==info.file_size:continue
        r.extra=info.compress_size+512
        data=z.read(info)
        dest.write_bytes(data)
        print(dest,len(data),flush=True)
with ThreadPoolExecutor(4) as p:list(p.map(fetch,[('eevee',i) for i in ('00001','00002','00004')]+[('vivid','1215408')]))
