"""Experimental dynamic conditioning for uploaded flat-lay tops."""
from pathlib import Path
import os
import cv2,numpy as np,torch
from conditioned import Student,STATE
from live_fabric import arm_memory

class Uploaded:
    def __init__(self,plan):
        self.adaptive=None
        self.shape_engine=None
        directory=Path('checkpoints/anchor_v1')
        if os.getenv('FORME_ANCHOR','0')=='1' and (directory/'engine.json').exists():
            try:
                from anchored import Anchored
                from benchmark_trt_recurrent import RecurrentEngine
                import json,hashlib,io
                meta=json.loads((directory/'engine.json').read_text())
                weights=(directory/'candidate.pt').read_bytes()
                engine=(directory/'step.plan').read_bytes()
                if any(hashlib.sha256(data).hexdigest()!=meta[key] for key,data in
                       [('weights',weights),('plan',engine)]):
                    raise ValueError('Mismatched model and engine')
                saved=torch.load(io.BytesIO(weights),map_location='cpu',weights_only=True)
                self.net=Anchored().eval()
                self.net.load_state_dict(saved['model'])
                self.net.cuda()
                self.adaptive=RecurrentEngine(engine,
                    ['input','h','anchor','cond','color'],['rgba','next_h','snapshot'])
                print('Anchored TensorRT student',saved['step'],flush=True)
                return
            except (RuntimeError,ImportError,OSError,KeyError,ValueError) as exc:
                print('Using previous upload renderer:',exc,flush=True)
        self.net=Student().eval()
        self.net.load_state_dict(torch.load(plan,map_location='cpu',weights_only=True)['model'])
        self.net.cuda().half()
        self.h=torch.zeros(STATE,device='cuda',dtype=torch.float16)
    def reset(self):
        self.adjustment=None
        self.arm_map=None
        if self.adaptive:
            self.adaptive.buffers['h'].zero_()
            self.adaptive.buffers['anchor'].zero_()
            if getattr(self,'shape_engine',None):self.shape_engine.reset()
            self.age=0
            self.locked=False
            return
        self.h.zero_()
    def select(self,code):
        im=cv2.imread('../showroom/data/'+code[5:]+'.jpg')
        if im is None:raise ValueError('Missing reference')
        self.prepare_fabric(im)
        im=cv2.resize(im,(144,192),interpolation=cv2.INTER_AREA)
        ref=torch.from_numpy(im[:,:,::-1].copy()).cuda().half().permute(2,0,1)[None]/127.5-1
        # Bound out-of-distribution changes using a familiar silhouette.
        mask=np.min(im,axis=2)<228
        ys,xs=np.where(mask)
        short=False
        if len(xs):
            height=ys.max()-ys.min()+1
            lower=mask[ys.min()+int(.61*height):ys.max()+1]
            short=np.count_nonzero(lower.any(0))<.77*(xs.max()-xs.min()+1)
        self.short=short
        if self.adaptive:
            from anchored import product
            from benchmark_trt_recurrent import RecurrentEngine
            shape=Path('checkpoints/public_v2/live')/('ruffle.plan' if short else 'ivory.plan')
            self.shape_engine=None
            if shape.exists() and os.getenv('FORME_SHAPE','1')=='1':
                try:
                    self.shape_engine=RecurrentEngine(shape.read_bytes(),['input','h'],['rgba','next_h'])
                    print('Silhouette support',shape.name,flush=True)
                except (OSError,RuntimeError) as exc:
                    print('Using student mask only',exc,flush=True)
            ref,color=product(im)
            self.adaptive.buffers['cond'].copy_(self.net.encode(ref[None].cuda()))
            self.adaptive.buffers['color'].copy_(color[None])
            self.reset()
            return
        anchor=cv2.imread('checkpoints/public_v2/'+('ruffle' if short else 'ivory')+'.png')
        anchor=cv2.resize(anchor,(144,192),interpolation=cv2.INTER_AREA)
        prior=torch.from_numpy(anchor[:,:,::-1].copy()).cuda().half().permute(2,0,1)[None]/127.5-1
        self.cond=self.net.encode(prior)*.93+self.net.encode(ref)*.07
        center=im[40:145,51:93].reshape(-1,3)
        color=np.median(center,axis=0)[::-1].copy()
        self.color=torch.tensor(color,device='cuda',dtype=torch.float32).view(1,3,1,1)/127.5-1
        self.reset()

    def prepare_fabric(self,im):
        self.adjustment=None
        self.texture=None
        self.length=1.10
        mask=(im.min(2)<232).astype(np.uint8)
        x,y,w,h=cv2.boundingRect(mask)
        if min(w,h)<30:return
        # Estimate torso width from the central connected run, excluding hanging cuffs.
        mid=x+w//2
        runs=[]
        for row in mask[y+int(.53*h):y+int(.77*h)]:
            gaps=np.flatnonzero(row==0)
            left=gaps[gaps<mid]
            right=gaps[gaps>mid]
            runs.append((left[-1]+1 if len(left) else x,right[0] if len(right) else x+w))
        a,b=np.median(runs,axis=0).astype(int)
        if b-a<.25*w:return
        rows=np.flatnonzero(mask[:,a:b].mean(1)>.55)
        if len(rows)<20:return
        top,bottom=rows[0],rows[-1]
        self.length=float(np.clip(.84*(bottom-top)/(b-a),.94,1.18))
        patch=im[top:bottom,a:b].astype(np.float32)
        valid=mask[top:bottom,a:b]
        shade=cv2.GaussianBlur(patch,(0,0),max(2,(b-a)*.045))
        base=np.median(patch[valid>0],axis=0)
        detail=.88*(patch-shade)+.68*(shade-base)
        edge=cv2.distanceTransform(np.pad(valid,1),cv2.DIST_L2,3)[1:-1,1:-1]
        detail*=np.clip(edge/max(2,(b-a)*.055),0,1)[:,:,None]
        # The horizontal sampling coordinate already compensates for mirror display.
        self.texture=cv2.resize(detail,(224,312),interpolation=cv2.INTER_AREA)

    def fit(self,layer,parts,joints):
        if not np.isfinite(joints).all():return
        center=joints[16:18,:2].mean(0)
        down=joints[0,:2]-center
        across=joints[16,:2]-joints[17,:2]
        length=float(np.linalg.norm(down))
        det=across[0]*down[1]-across[1]*down[0]
        if length<35 or det<.28*length**2:return
        corners=np.array([center+i*across+j*down for i in (-.85,.85) for j in (-.1,1.48)])
        x,y=np.maximum(0,np.floor(corners.min(0)).astype(int))
        r,b=np.minimum(layer.shape[1::-1],np.ceil(corners.max(0)).astype(int))
        if r<=x or b<=y:return
        roi=layer[y:b,x:r]
        p=parts[y:b,x:r]
        yy,xx=np.ogrid[y:b,x:r]
        dx=xx.astype(np.float32)-center[0]
        dy=yy.astype(np.float32)-center[1]
        u=(dx*down[1]-dy*down[0])/det
        v=(dy*across[0]-dx*across[1])/det
        visible=(roi[:,:,3]>170)&(np.abs(u)<.29)&(v>.45)&(v<1.36)
        arm=(p>=15)&(p<=22)|(p==3)|(p==4)
        hem=np.where(visible&~arm,v,0).max(axis=0)
        hem=hem[hem>.62]
        if len(hem)>10 and b<layer.shape[0] and not np.any(arm&(np.abs(u)<.46)&(v>.65)):
            shift=float(np.clip(self.length-np.median(hem),-.09,.16))
            self.adjustment=shift if self.adjustment is None else .82*self.adjustment+.18*shift
        if self.adjustment is not None:
            weight=np.clip((v-.34)/(self.length-.34),0,1)*np.clip((.82-np.abs(u))/.24,0,1)
            weight[cv2.dilate(arm.astype(np.uint8),np.ones((5,5),np.uint8))>0]=0
            offset=weight*self.adjustment
            mx=(dx+center[0]-offset*down[0]).astype(np.float32)
            my=(dy+center[1]-offset*down[1]).astype(np.float32)
            roi[:]=cv2.remap(layer,mx,my,cv2.INTER_LINEAR)
        if self.texture is None:return
        th,tw=self.texture.shape[:2]
        tex=cv2.remap(self.texture,((.5-u*.88)*(tw-1)).astype(np.float32),
                      (v*(th-1)/self.length).astype(np.float32),cv2.INTER_LINEAR)
        valid=((p==1)|(p==2))&(roi[:,:,3]>185)
        strength=np.clip((det/length**2-.28)/.28,0,1)
        feather=np.clip((.55-np.abs(u))/.14,0,1)
        alpha=cv2.GaussianBlur(valid.astype(np.float32),(5,5),1)*valid*strength*feather
        roi[:,:,:3]=np.clip(roi[:,:,:3]+tex*alpha[:,:,None],0,255)
    def remember(self,joints,pixels):
        if not self.adaptive or self.locked:return
        self.age+=1
        if self.age<2 or not np.isfinite(joints).all():return
        center=joints[16:18,:2].mean(0)
        width=joints[16,0]-joints[17,0]
        length=np.linalg.norm(joints[0,:2]-center)
        if length<35 or width<.47*length:return
        if np.any(np.abs(joints[20:22,0]-center[0])<.45*width):return
        a=pixels[:,:,3]
        if not 2200<cv2.countNonZero(cv2.compare(a,180,cv2.CMP_GT))<30000:return
        self.adaptive.buffers['anchor'].copy_(self.adaptive.buffers['snapshot'])
        self.locked=True
        if not getattr(self,'reported',False):
            print('Saved first clear garment view',self.age,flush=True)
            self.reported=True

    def __call__(self,x):
        if self.adaptive:
            self.arm_map,keep=arm_memory(x,self.arm_map)
            if keep is not None:
                self.adaptive.buffers['h'].mul_(keep)
                if self.shape_engine:self.shape_engine.buffers['h'].mul_(keep)
            rgba=self.adaptive(x)
            if self.shape_engine:
                # Average alpha only. Retain color and learned folds from the uploaded garment.
                from anchored import blended_mask
                prior=self.shape_engine(x)[:,3:]
                a=blended_mask((rgba[:,3:]+1)*.5,(prior+1)*.5,x,self.short)
                rgba[:,3:].copy_(a*2-1)
            return rgba
        raw,self.h=self.net(x.half(),self.cond,self.h)
        rgb=raw[:,:3].float()
        alpha=raw[:,3:].float().sigmoid()
        mean=(rgb*alpha).sum((2,3),keepdim=True)/alpha.sum((2,3),keepdim=True).clamp_min(1)
        return torch.cat(((self.color+.8*(rgb-mean)).clamp(-1,1),2*alpha-1),1)
