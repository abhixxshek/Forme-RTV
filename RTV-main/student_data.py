"""Build local training references and aligned, foreground-only FASHN targets."""
from pathlib import Path
import sys, os, json, subprocess
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'training-data'
OUT=ROOT/'RTV-main/checkpoints/conditioned_v1'
OUT.mkdir(exist_ok=True)
SETS=[('rose',DATA/'seq_full',1920,0,150),
      ('jersey',DATA/'studio/g_2a680c0e132e44ad/seq',1000,500,50)]
SIZE=(288,384)

def sample(seq,i):
    return np.load(seq/f'{i:05d}.npz',allow_pickle=False)

def mask(z,blue=False):
    a=(z['alpha']>127).astype(np.uint8)
    if blue:
        # Specific to the pale blue Studio take with black trousers.
        # Avoid learning a trouser-shaped hem or the reddish curtains.
        rgb=z['rgb']
        a[(rgb[:,:,2]<89)|(rgb[:,:,0].astype(float)>rgb[:,:,2]+12.)]=0
        a=cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(a)
    if n<2:return a
    area=stats[1:,4]
    return (labels==1+area.argmax()).astype(np.uint8)

def teacher():
    for name,seq,cut,ref,i in SETS:
        assert i<cut and ref<cut
        with sample(seq,ref) as z:
            m=mask(z,name=='jersey')
            x,y,w,h=cv2.boundingRect(m)
            product=np.where(m[:,:,None]>0,z['rgb'],255)[y:y+h,x:x+w,::-1]
            product=cv2.copyMakeBorder(product,10,10,10,10,cv2.BORDER_CONSTANT,value=(255,255,255))
            path=OUT/(name+'.png')
            cv2.imwrite(str(path),product)
        dst=OUT/f'{name}-{i}.png'
        if dst.exists():continue
        cap=cv2.VideoCapture(str(seq.parent/'take.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,bgr=cap.read()
        cap.release()
        if not ok:raise ValueError('No frame')
        with sample(seq,i) as z:
            meta=json.loads((seq/'dataset_info.json').read_text())
            bgr=cv2.resize(bgr,(meta['width'],meta['height']))
            view=cv2.warpAffine(bgr,z['affine'],(432,576))
            if np.abs(view[:,:,::-1].astype(float)-z['rgb'])[mask(z)>0].mean()>12:
                raise ValueError('Take and mask are not aligned')
            result=subprocess.run([sys.executable,str(ROOT/'RTV-main/photo_worker.py'),str(path),'tops','flat-lay'],
                 input=cv2.imencode('.png',view)[1].tobytes(),stdout=subprocess.PIPE,check=True,timeout=300)
            rgb=cv2.resize(cv2.imdecode(np.frombuffer(result.stdout,np.uint8),1),(432,576),interpolation=cv2.INTER_AREA)
            keep=cv2.erode(mask(z,name=='jersey'),np.ones((7,7),np.uint8))
            rgb[keep==0]=0
            cv2.imwrite(str(dst),rgb)
            print('teacher ready',dst,flush=True)
if __name__=='__main__':teacher()
