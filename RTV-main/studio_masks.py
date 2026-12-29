from pathlib import Path
import sys, json, tarfile, io
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.rtv/packages'))
import cv2
import numpy as np
from VITON.human_parse import HumanParser

job = Path(sys.argv[1])
frames = job/'frames'
frames.mkdir(exist_ok=True)

def isolate_top(image, mask):
    """Split connected top and trousers using upper and lower fabric samples."""
    x,y,w,h = cv2.boundingRect(mask)
    if h < 40 or h < w*1.15:
        return mask
    tile = mask[y:y+h,x:x+w]
    lab = cv2.cvtColor(image[y:y+h,x:x+w], cv2.COLOR_BGR2LAB).astype(np.float32)
    rows = np.arange(h)[:,None]/h
    upper = lab[(tile>0) & (rows>.13) & (rows<.32)]
    lower = lab[(tile>0) & (rows>.72) & (rows<.88)]
    if min(len(upper),len(lower)) < 30:
        return mask
    top = np.median(upper,axis=0)
    difference = np.median(lower,axis=0)-top
    separation = difference@difference
    if separation < 22**2:
        return mask
    distance = ((lab-top)@difference)/separation
    # Bias toward keeping dark folds on the upper half of a sleeve.
    remove = (distance > np.clip(.98-.76*rows,.25,.82)) & (rows>.27)
    tile[remove | (rows>.78)] = 0
    tile[:] = cv2.morphologyEx(tile,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return mask

def segment():
    metadata=json.loads((job/'job.json').read_text()) if (job/'job.json').exists() else {}
    category=metadata.get('mask_class')
    if category:
        runtime=Path(__file__).resolve().parents[1]/'.rtv'
        sys.path.insert(0,str(runtime/'photo-libs'))
        from fashn_human_parser import FashnHumanParser,LABELS_TO_IDS
        parser=FashnHumanParser(str(runtime/'weights/parser'))
        target=LABELS_TO_IDS[category]
        print('Segmenting',category,'on',parser.device,flush=True)
    else:
        parser = HumanParser()
    cap = cv2.VideoCapture(str(job/'take.mp4'))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 24 <= count <= 18000 or not cap.get(cv2.CAP_PROP_FPS):
        raise ValueError("Use a readable video with 24 to 18,000 frames.")
    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Decode failed at frame {i}")
        h,w = frame.shape[:2]
        scale = min(1, 1024/max(h,w))
        preview = cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        path = frames/f'{i:06d}'
        if path.with_suffix('.png').exists():continue
        if category:
            labels=parser.predict(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB))
            mask=(labels==target).astype(np.uint8)*255
        else:
            labels = parser(preview)
            mask = (labels==4).astype('uint8')*255
            # Clothing includes trousers. Prefer the connected region at chest height.
            person = cv2.boundingRect((labels!=0).astype('uint8'))
            x,y,pw,ph = person
            if ph:
                n, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
                chest = y+ph*.32
                for k in range(1,n):
                    if stats[k,1]>chest+.19*ph or stats[k,4]<pw*ph*.0004:
                        mask[ids==k]=0
            mask = isolate_top(preview,mask)
        if not cv2.imwrite(str(path.with_suffix('.jpg')),preview) or not cv2.imwrite(str(path.with_suffix('.png')),mask):
            raise IOError('Cannot write frame previews')
        if i%10==0: print('Segmenting',i+1,count,flush=True)
    cap.release()
    (job/'video.json').write_text(json.dumps(dict(width=w,height=h,count=count)))

def pack():
    info=json.loads((job/'video.json').read_text())
    rgba=np.zeros((info['height'],info['width'],4),np.uint8)
    with tarfile.open(job/'masks.tmp','w') as archive:
        for i in range(info['count']):
            mask=cv2.imread(str(frames/f'{i:06d}.png'),0)
            rgba[:,:,3]=cv2.resize(mask,(info['width'],info['height']),interpolation=cv2.INTER_NEAREST)
            ok,data=cv2.imencode('.png',rgba,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if not ok: raise IOError('Mask encoding failed')
            entry=tarfile.TarInfo(f'{i:06d}.png')
            entry.size=data.nbytes
            archive.addfile(entry,io.BytesIO(data.tobytes()))
            if i%10==0: print('Packing',i+1,info['count'],flush=True)
    (job/'masks.tmp').replace(job/'masks.tar')

if sys.argv[2]=='segment': segment()
else: pack()
