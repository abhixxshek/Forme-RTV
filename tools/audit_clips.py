from pathlib import Path
import sys,json
sys.path.insert(0,str(Path('.rtv/packages').resolve()))
import cv2,numpy as np
manifest=[]
for folder in [*sorted(Path('training-data/eevee').glob('0*')),Path('training-data/vivid/1215408')]:
    e=folder.parent.name=='eevee'
    video,mask,pose,ref=[next(folder.glob(k)) for k in (('video_0.mp4','video_0_mask.mp4','video_0_densepose.mp4','garment.png') if e else ('videos_*.mp4','agnostic_mask*.mp4','densepose*.mp4','images*.jpg'))]
    stats=[]
    for file in [video,mask,pose]:
        cap=cv2.VideoCapture(str(file))
        n=int(cap.get(7))
        cap.set(1,n//2)
        ok,frame=cap.read()
        assert ok
        stats.append((n,round(cap.get(5),3),frame.shape[:2]))
        if file==mask:
            cv2.imwrite('tmp/mask'+folder.name+'.jpg',cv2.resize(frame,(180,270)))
        cap.release()
    assert cv2.imread(str(ref)) is not None
    print(folder,stats)
    manifest.append(dict(product=str(ref),video=str(video),mask=str(mask),pose=str(pose),streams=stats,split='train',requires_review=True))
Path('training-data/public-index.json').write_text(json.dumps(manifest,indent=2))
