"""Predict appearance relative to product color and remember a generated view."""
from conditioned import Student,STATE,torch,nn,F
import numpy as np,cv2

def blended_mask(alpha,prior,pose,short):
    # SSDP red/blue differ on arms only. The hands have matching red and blue.
    mixed=(alpha+prior)*.5
    if short:return mixed
    arms=(pose[:,3:4]-pose[:,5:6]).abs()>1.5
    return torch.where(arms,torch.maximum(mixed,.94*prior),mixed)

def product(im):
    im=cv2.resize(im,(144,192),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    inner=im[36:150,50:94].reshape(-1,3)
    ink=inner[inner.min(1)<245]
    tone=np.median(ink if len(ink)>500 else inner,axis=0)
    return (torch.from_numpy(im).permute(2,0,1).float()/127.5-1,
            torch.tensor(tone,dtype=torch.float32).view(3,1,1)/127.5-1)

class Anchored(Student):
    def __init__(self):
        super().__init__()
        self.snapshot=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,48,1))
        nn.init.zeros_(self.snapshot[-1].bias)

    def step(self,pose,h,anchor,cond,color):
        raw,h=super().forward(pose,cond+anchor,h)
        alpha=raw[:,3:].sigmoid()
        # Keep the actual reference hue through the whole sequence.
        rgb=raw[:,:3]
        avg=(rgb*alpha).sum((2,3),keepdim=True)/alpha.sum((2,3),keepdim=True).clamp_min(1)
        rgb=(color+.85*(rgb-avg)).clamp(-1,1)
        return torch.cat((rgb,raw[:,3:]),1),h

    def capture(self,out):
        alpha=out[:,3:].sigmoid()
        view=torch.cat((out[:,:3]*alpha,alpha),1).detach()
        return .35*self.snapshot(F.avg_pool2d(view,8)).tanh()

class StreamingStep(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net

    def forward(self,x,h,anchor,cond,color):
        raw,h=self.net.step(x,h,anchor,cond,color)
        rgba=torch.cat((raw[:,:3],raw[:,3:].sigmoid()*2-1),1)
        return rgba,h,self.net.capture(raw)

