"""FASHN teacher keyframes, aligned with the actual student crop."""
from photo_worker import MirrorPhoto,torch,Image,np,ROOT
import cv2,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'training-data/expand'
torch.set_num_threads(3)
with torch.inference_mode():
    engine=MirrorPhoto(weights_dir=str(ROOT/'weights'),device='cuda')
    for meta in sorted(root.glob('*/clips.json')):
        folder=meta.parent
        info=json.loads(meta.read_text())
        if not info['starts'] or info['split']!='train' or folder.name in ('00014','1001003','00017'):continue
        def score(key):
            x=np.load(folder/(key+'.npy'))[0]
            return (x[95:190,110:178,9]>127).sum()
        key=max(info['starts'],key=score)
        dest=folder/(key+'-teacher.png')
        if dest.exists():continue
        person=Image.open(folder/(key+'.jpg')).convert('RGB')
        product=Image.open(next(folder.glob('ref.*'))).convert('RGB')
        result=engine(person,product,category='tops',garment_photo_type='flat-lay',
                      num_timesteps=30,num_samples=1,seed=42).images[0]
        frame=cv2.resize(np.asarray(result),person.size,interpolation=cv2.INTER_AREA)
        target=cv2.warpAffine(frame,np.load(folder/(key+'-aff.npy')),(288,384))
        assert cv2.imwrite(str(dest),target[:,:,::-1])
        print(folder.name,key,torch.cuda.max_memory_allocated()/2**20,flush=True)

