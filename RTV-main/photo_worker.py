"""One shot per process so all photo VRAM is returned to the live mirror."""
import sys, os, time, io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'.rtv'
sys.path[:0] = [str(ROOT/p) for p in ('photo-libs','fashn/src','packages')]
os.environ.update(HF_HOME=str(ROOT/'hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
output = sys.stdout.buffer
sys.stdout = sys.stderr
from PIL import Image
import torch
import numpy as np
from fashn_vton.pipeline import TryOnPipeline, TryOnModel, load_checkpoint, DWposeDetector, FashnHumanParser

class MirrorPhoto(TryOnPipeline):
    def _setup_tryon_model(self):
        # Avoid allocating a second copy of the checkpoint on the GPU.
        self.tryon_model = TryOnModel()
        self.tryon_model.load_state_dict(load_checkpoint(str(ROOT/'weights/model.safetensors'), device='cpu'))
        self.tryon_model.to(self.device,dtype=self.inference_dtype).eval()

    def _setup_pose_model(self):
        self.pose_model = DWposeDetector(checkpoints_dir=str(ROOT/'weights/dwpose'),device='cpu')

    def _setup_hp_model(self):
        path = ROOT/'weights/parser'
        self.hp_model = FashnHumanParser(model_id=str(path) if (path/'model.safetensors').exists()
                                        else 'fashn-ai/fashn-human-parser',device='cpu')

if __name__=='__main__':
    start=time.perf_counter()
    torch.set_num_threads(4)
    garment, category, style = sys.argv[1:]
    person=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB')
    product=Image.open(garment).convert('RGB')
    if style=='flat-lay':
        # Reclaim wasted resolution from large near-white catalogue borders.
        ink=np.min(np.asarray(product),axis=2)<248
        ys,xs=np.nonzero(ink)
        w,h=product.size
        if len(xs)>w*h*.025:
            pad=round(max(w,h)*.045)
            box=(max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),
                 min(w,int(xs.max())+pad+1),min(h,int(ys.max())+pad+1))
            if (box[2]-box[0])*(box[3]-box[1])>.20*w*h:
                product=product.crop(box)
    with torch.inference_mode():
        pipeline=MirrorPhoto(weights_dir=str(ROOT/'weights'),device='cuda')
        ready=time.perf_counter()
        result=pipeline(person,product,category=category,
                        garment_photo_type=style,num_timesteps=30,num_samples=1,seed=42)
    torch.cuda.synchronize()
    print('FASHN',torch.cuda.get_device_name(), 'setup %.2fs render %.2fs peak %.0f MiB' %
          (ready-start,time.perf_counter()-ready,torch.cuda.max_memory_allocated()/2**20),flush=True)
    result.images[0].save(output,format='PNG')
    output.flush()
