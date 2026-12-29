"""Reuse measured pose streams and isolate lower garments for the shared renderer."""
import sys,json
from pathlib import Path
base=Path.cwd()
sys.path[:0]=[str(base/'.rtv/photo-libs'),str(base/'.rtv/packages')]
import torch,numpy as np,cv2
from fashn_human_parser import FashnHumanParser
torch.set_num_threads(2)
parser=FashnHumanParser(str(base/'.rtv/weights/parser'),device='cuda')
for key in ('00001','00002'):
    folder=base/'training-data/eevee'/key
    cap=cv2.VideoCapture(str(folder/'video_0.mp4'))
    dest=folder/'pants'
    dest.mkdir(exist_ok=True)
    retained=[]
    for i in range(int(cap.get(7))):
        ok,im=cap.read()
        src=folder/'seq'/f'{i:05d}.npz'
        if not ok or not src.exists():continue
        a=(parser.predict(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))==6).astype(np.uint8)*255
        with np.load(src) as z:
            mask=cv2.warpAffine(a,z['affine'],(432,576),flags=cv2.INTER_NEAREST)
            if cv2.countNonZero(mask)<4500:continue
            rgb=cv2.warpAffine(cv2.copyTo(im,a),z['affine'],(432,576))[:,:,::-1]
            np.savez(dest/src.name,alpha=mask,rgb=rgb,vm=z['vm'],dp=z['dp'])
            retained.append(i)
            if i==20:cv2.imwrite(str(dest/'check.jpg'),rgb[:,:,::-1])
    cap.release()
    print(key,len(retained),flush=True)
    (dest/'dataset_info.json').write_text(json.dumps(dict(retained=retained)))
