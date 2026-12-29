import json,sys,io,tarfile,subprocess
from pathlib import Path
import numpy as np,cv2
root=Path.cwd()
rows=json.loads(Path('training-data/review-queue.json').read_text())
for k in [0,3,1,2]:
    row=rows[k]
    src=Path(row['video']).resolve()
    d=src.parent
    dest=d/'refined.tar'
    if not dest.exists():
        if k==2:
            sys.path.insert(0,str(root/'.rtv/photo-libs'))
            from fashn_human_parser import FashnHumanParser
            parser=FashnHumanParser(str(root/'.rtv/weights/parser'),device='cuda')
        cap=cv2.VideoCapture(str(src))
        samples=[]
        excluded=[]
        with tarfile.open(d/'candidate.tar') as raw,tarfile.open(d/'refined.tmp','w') as out:
            for i,m in enumerate(raw):
                ok,x=cap.read()
                assert ok
                rgba=cv2.imdecode(np.frombuffer(raw.extractfile(m).read(),np.uint8),-1)
                a=rgba[:,:,3].copy()
                if k==2:a=(parser.predict(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))==4).astype(np.uint8)*255
                if k==0:a[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)>100]=0
                if k==3:
                    b,g,r=cv2.split(x)
                    a[(b<95)|(r.astype(float)-b>36)]=0
                a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
                n,l,s,_=cv2.connectedComponentsWithStats(a)
                keep=s[:,4]>max(100,a.size*.001)
                keep[0]=False
                a[~keep[l]]=0
                if (k!=2 and i in row['flagged']) or not .022<(a>0).mean()<.55:
                    a.fill(0)
                    excluded.append(i)
                rgba[:,:,3]=a
                data=cv2.imencode('.png',rgba,[16,1])[1].tobytes()
                info=tarfile.TarInfo(m.name)
                info.size=len(data)
                out.addfile(info,io.BytesIO(data))
                if i in (20,50,80,100,150,204,250,300):
                    samples.append(cv2.resize(cv2.copyTo(x,a),(135,180)))
        cap.release()
        cv2.imwrite(str(d/'refined.jpg'),np.hstack(samples))
        (d/'excluded.json').write_text(json.dumps(excluded))
        print(src,len(excluded),'excluded',flush=True)
        (d/'refined.tmp').replace(dest)
    if k!=2:
        subprocess.run([sys.executable,'-u','RTV-main/prepare_take.py',str(src),str(dest),str(d/'seq'),'--sequence','--resume','--limit','1000'],check=True)

