import native_mirror as m
from native_mirror import cv2,np,glfw
from native_blouse import CODE
import json,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
CODE=os.getenv('RTV_MOTION_CODE',CODE)

root=Path('../training-data/seq_full')
meta=json.loads((root/'dataset_info.json').read_text())
video=cv2.VideoCapture('../training-data/take.mp4')
video.set(cv2.CAP_PROP_POS_FRAMES,1920)
w,h=360,640
frames=[]
for i in range(1920,2136):
    ok,bgr=video.read()
    assert ok
    if i<1952 or 2010<=i<2042 or i>=2096:
        with np.load(root/f'{i:05d}.npz') as item:
            affine=item['affine'].copy()
            affine[:,0]*=meta['width']/w
            affine[:,1]*=meta['height']/h
            target=cv2.warpAffine(item['alpha'],affine,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        frames.append((i,cv2.resize(bgr,(w,h)),target))
video.release()
os.environ["RTV_FPN_TRT"]="16"
display,pipeline=m.initialize(w,h,True,True)
scores=[]
def result(packet):
    i,_,_,image,layer,_=packet
    target=frames[len(scores)][2]>127
    pred=layer[:,:,3]>127 if layer is not None else np.zeros_like(target)
    scores.append((target&pred).sum()/max(1,(target|pred).sum()))
    if i in [1930,2027,2110,2135] and layer is not None:
        comparison=np.hstack([cv2.copyTo(image,target.astype('uint8')),cv2.copyTo(layer[:,:,:3],pred.astype('uint8'))])
        cv2.imwrite(f'../tmp/arms-{CODE}-{i}.jpg',comparison)
    if len(scores) in [32,64,104]:
        print(i,'IoU',round(np.mean(scores[0 if i<2000 else 32 if i<2090 else 64:]),4),flush=True)
with ThreadPoolExecutor(1) as pool:
    pool.submit(pipeline.run,((i,i/30,CODE,bgr) for i,bgr,_ in frames),result,False,30).result()
print('overall',np.mean(scores),'misses',scores.count(0),flush=True)
