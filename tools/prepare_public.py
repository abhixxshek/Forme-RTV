"""Generate provisional RTV mask tar files; keep review separate from publication."""
import io,json,sys,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.rtv'/p) for p in ('photo-libs','packages')]
import torch,numpy as np,cv2
from fashn_human_parser import FashnHumanParser
torch.set_num_threads(2)
cv2.setNumThreads(1)
parser=FashnHumanParser(str(root/'.rtv/weights/parser'),device='cuda')
for row in json.loads((root/'training-data/public-index.json').read_text()):
    src=root/row['video']
    cap=cv2.VideoCapture(str(src))
    count=int(cap.get(7))
    areas=[]
    tmp=src.parent/'candidate.tmp'
    with tarfile.open(tmp,'w') as tar:
        for i in range(count):
            ok,bgr=cap.read()
            if not ok:raise RuntimeError(i)
            labels=parser.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            a=(labels==3).astype(np.uint8)*255
            assert a.shape==bgr.shape[:2]
            areas.append(round(float(a.mean()/255),5))
            pixels=np.zeros((*a.shape,4),np.uint8)
            pixels[:,:,3]=a
            data=cv2.imencode('.png',pixels,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
            info=tarfile.TarInfo(f'{i:05d}.png')
            info.size=len(data)
            tar.addfile(info,io.BytesIO(data))
            if i==count//2:cv2.imwrite(str(src.parent/'review.png'),cv2.resize(cv2.copyTo(bgr,a),(240,320)))
    cap.release()
    tmp.replace(src.parent/'candidate.tar')
    flagged=[i for i,v in enumerate(areas) if v<.025 or v>.8 or (i and abs(v-areas[i-1])>.07)]
    (src.parent/'review.json').write_text(json.dumps(dict(areas=areas,flagged=flagged)))
    print(src,count,'flagged',len(flagged),flush=True)
