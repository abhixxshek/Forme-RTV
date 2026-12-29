"""Shared top student. Hold out complete products, checkpoint on validation only."""
from anchored import Anchored,product,STATE,torch,np,cv2,F
import json,time,random
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent/'checkpoints/anchor_v1'
out.mkdir(exist_ok=True)
torch.set_num_threads(3)
cv2.setNumThreads(1)
def batches():
    groups={'train':[],'val':[],'test':[]}
    for file in sorted((root/'training-data/expand').glob('*/clips.json')):
        folder=file.parent
        meta=json.loads(file.read_text())
        phase=meta['split']
        if folder.name=='00011':phase='val'
        if folder.name in ('00014','1001003','00017'):continue # long outerwear and layered hoodie
        ref,tone=product(cv2.imread(str(next(folder.glob('ref.*')))))
        for key in meta['starts']:
            clip=np.load(folder/(key+'.npy'))
            for frame in clip:
                mask=frame[:,:,9]
                _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
                keep=stats[:,4]>max(32,cv2.countNonZero(mask)*.025)
                keep[0]=False
                mask[~keep[labels]]=0
            t=folder/(key+'-teacher.png')
            teacher=cv2.imread(str(t))[:,:,::-1].copy() if t.exists() else None
            groups[phase].append((ref,tone,clip,teacher))
    for version,names in [('public_v2',['ivory','ruffle','onyx']),('conditioned_v1',['rose','jersey'])]:
        path=root/'RTV-main/checkpoints'/version
        for name in names:
            ref,tone=product(cv2.imread(str(path/(name+'.png'))))
            clips=np.memmap(path/(name+'-train.bin'),np.uint8,'r').reshape(-1,4,384,288,10)
            for clip in clips[::max(1,len(clips)//10)][:10]:
                groups['train'].append((ref,tone,clip,None))
            if name in ('rose','jersey'):
                index=150 if name=='rose' else 50
                keys=json.loads((path/(name+'-train.json')).read_text())
                guide=cv2.imread(str(path/f'{name}-{index}.png'))
                guide=cv2.resize(guide,(288,384),interpolation=cv2.INTER_AREA)
                groups['train'].append((ref,tone,clips[keys.index(index)],guide[:,:,::-1].copy()))
    print('Clips', {k:len(v) for k,v in groups.items()},flush=True)
    return groups

def tensors(rows):
    refs,tones,clips,teachers=zip(*rows)
    data=torch.from_numpy(np.stack(clips)).cuda().permute(0,1,4,2,3).float()/255
    return torch.stack(refs).cuda(),torch.stack(tones).cuda(),data,teachers

def vary_framing(refs,rng):
    # Simulate catalog padding and off-center product photos. Keep reference
    # colors and lettering intact, and never move the aligned teacher target.
    transforms=[]
    for _ in refs:
        scale=rng.uniform(.92,1.16)
        transforms.append([[scale,rng.uniform(-.025,.025),rng.uniform(-.07,.07)],
                           [0,scale*rng.uniform(.96,1.04),rng.uniform(-.06,.06)]])
    grid=F.affine_grid(refs.new_tensor(transforms),refs.shape,align_corners=False)
    return 1-F.grid_sample(1-refs,grid,align_corners=False)

def rollout(net,refs,tones,x,anchor=True):
    cond=net.encode(refs)
    h=cond.new_zeros(len(x),*STATE[1:])
    snapshot=torch.zeros_like(cond)
    outputs=[]
    for i,frame in enumerate(x.unbind(1)):
        raw,h=net.step(frame[:,:6]*2-1,h,snapshot,cond,tones)
        if i==1 and anchor:snapshot=net.capture(raw)
        outputs.append(raw)
    return torch.stack(outputs,1).float()

def errors(y,x):
    mask=x[:,:,9:]
    alpha=y[:,:,3:].sigmoid()
    truth=x[:,:,6:9]*2-1
    err=y[:,:,:3]-truth
    edge=(F.max_pool2d(mask.flatten(0,1),5,1,2)+F.max_pool2d(-mask.flatten(0,1),5,1,2)).view_as(mask)
    arms=(x[:,:,3:6].amax(2,True)!=x[:,:,3:6].amin(2,True)).float()
    weight=1+3*edge+2*arms
    shape=(F.binary_cross_entropy_with_logits(y[:,:,3:],mask,reduction='none')*weight).mean()
    dice=1-2*(alpha*mask).sum()/(alpha.sum()+mask.sum()+1)
    # The lowest visible torso pixel in each central column, in normalized crop units.
    def hem(a):
        v=torch.linspace(0,1,384,device=a.device).view(1,1,1,-1,1)
        return (a[:,:,:,:,120:168]*v).amax(3)
    target=hem(mask)
    height=((hem(alpha)-target).abs()*(target>.2)).mean()
    def avg(a,m):return (a.abs()*m).sum()/(m.sum()*a.shape[2]+1)
    color=avg(err,mask)
    texture=sum(avg(err.diff(dim=d),mask.narrow(d,1,mask.size(d)-1)*mask.narrow(d,0,mask.size(d)-1)) for d in (-1,-2))
    motion=avg(err.diff(dim=1),mask[:,1:]*mask[:,:-1])+((alpha-mask).diff(dim=1).abs()*weight[:,1:]).mean()
    return 2*shape+2*dice+2*height+3*color+1.6*texture+1.4*motion

def distill(y,x,teachers):
    guide=torch.from_numpy(np.stack(teachers)).cuda().permute(0,3,1,2).float()/127.5-1
    keep=-F.max_pool2d(-x[:,0,9:],7,1,3)
    difference=(guide-(x[:,0,6:9]*2-1)).abs().mean(1,True)
    keep=keep*(difference<.32)*torch.exp(-3*difference)
    return ((y[:,0,:3]-guide).abs()*keep).sum()/(3*keep.sum()+1)

def feature_extractor():
    from torchvision.models.vgg import make_layers,cfgs
    features=make_layers(cfgs['E'])[:12]
    weights=torch.load(root/'training-data/vgg19-dcbb9e9d.pth',weights_only=True,map_location='cpu')
    features.load_state_dict({k:weights['features.'+k] for k in features.state_dict()})
    return features.eval().requires_grad_(False).cuda()

def perceptual(features,y,x):
    mask=x[:,0,9:]
    pred=(y[:,0,:3]+1)*.5
    rgb=torch.cat((pred*mask,x[:,0,6:9]*mask))
    crop=F.interpolate(rgb[:,:,36:264,36:252],size=(128,128),mode='bilinear',align_corners=False)
    normalized=(crop-crop.new_tensor([.485,.456,.406])[None,:,None,None])/.225
    synth,real=features(normalized).chunk(2)
    return F.l1_loss(synth,real)

def correspondence(clip):
    # Backward motion from the last frame to the preceding frame, on visible cloth only.
    grays=[cv2.resize(cv2.cvtColor(im[:,:,6:9],cv2.COLOR_RGB2GRAY),(144,192)) for im in clip[-2:]]
    flow=cv2.calcOpticalFlowFarneback(grays[1],grays[0],None,.5,3,13,3,5,1.1,0)
    yy,xx=np.mgrid[:192,:144]
    return np.float32((flow+np.stack([xx,yy],-1))/[143,191]*2-1)

def flow_error(y,x,grid):
    rgb=x[:,:,6:9]*2-1
    mask=x[:,:,9:]
    def warp(t):return F.grid_sample(t,grid,align_corners=True)
    def half(t):return F.interpolate(t,(192,144),mode='bilinear',align_corners=True)
    keep=warp(mask[:,-2])*half(mask[:,-1])
    confidence=torch.exp(-5*(warp(rgb[:,-2])-half(rgb[:,-1])).abs().mean(1,True))
    err=y[:,:,:3]-rgb
    residual=warp(err[:,-2])-half(err[:,-1])
    return (residual.abs()*keep*confidence).sum()/(3*keep.sum()+1)

@torch.no_grad()
def evaluate(net,rows,anchor=True):
    net.eval()
    values=[]
    for row in rows:
        refs,tones,x,_=tensors([row])
        y=rollout(net,refs,tones,x,anchor)
        a=y[:,:,3:].sigmoid()
        m=x[:,:,9:]
        iou=((a>.5)&(m>.5)).sum()/((a>.5)|(m>.5)).sum().clamp_min(1)
        mae=((y[:,:,:3]-x[:,:,6:9]*2+1).abs()*m).sum()/(3*m.sum()+1)
        values.append(torch.stack([iou,mae,(a-m).diff(dim=1).abs().mean()]))
    net.train()
    return torch.stack(values).mean(0).tolist()

def train(refine=False):
    torch.manual_seed(33)
    net=Anchored()
    base=out/'pilot.pt' if refine else out.parent/'public_v2/best.pt'
    checkpoint=torch.load(base,map_location='cpu',weights_only=True)
    net.load_state_dict(checkpoint['model'],strict=refine)
    net.cuda().to(memory_format=torch.channels_last)
    groups=batches()
    features=feature_extractor()
    grids={id(r):correspondence(r[2]) for r in groups['train']}
    teach=[r for r in groups['train'] if r[-1] is not None]
    assert teach and groups['val'] and groups['test']
    print(torch.cuda.get_device_name(),'FASHN pairs',len(teach),flush=True)
    if refine and len(teach)<10:
        raise RuntimeError('Complete the paired FASHN keyframes before refinement.')
    if (out/'stop').exists():
        print('Stop file present. No training started.')
        return
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00025,fused=True)
    start=time.monotonic()
    best=-100
    for step in range(601 if refine else 1201):
        if step:
            rng=random.Random(step+1200 if refine else step)
            # Optimize the actual single-person inference path. Updating batch
            # statistics four times from the same three videos causes drift.
            if refine:net.eval()
            kd=step%5==0
            if kd:
                offset=(step//5-1)*3
                rows=[teach[(offset+j)%len(teach)] for j in range(3)]
            else:
                rows=rng.sample(groups['train'],k=3)
            refs,tones,x,teachers=tensors(rows)
            if refine and step%4:refs=vary_framing(refs,rng)
            optimizer.param_groups[0]['lr']=(.000025 if step<400 else .000008) if refine else (.00025 if step<700 else .00008)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=rollout(net,refs,tones,x,step%7!=0)
            loss=errors(y,x)
            grid=torch.from_numpy(np.stack([grids[id(r)] for r in rows])).cuda()
            loss=loss+.6*flow_error(y,x,grid)
            if step%3==0:loss=loss+.08*perceptual(features,y,x)
            if kd:loss=loss+.65*distill(y,x,teachers)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
            optimizer.step()
        if step%(50 if refine else 100)==0:
            metrics=evaluate(net,groups['val'])
            print('validation',step,metrics,round(time.monotonic()-start,1),flush=True)
            score=metrics[0]-.4*metrics[1]-metrics[2]
            if step and score>best:
                best=score
                total=checkpoint['step']+step if refine else step
                torch.save(dict(model=net.state_dict(),step=total,validation=metrics,
                    teacher_pairs=len(teach) if step else checkpoint.get('teacher_pairs',0),
                    refinement=step if refine else 0),out/'candidate.tmp')
                (out/'candidate.tmp').replace(out/'candidate.pt')
            if (out/'stop').exists():return
    ck=torch.load(out/'candidate.pt',weights_only=True)
    net.load_state_dict(ck['model'])
    results=dict(step=ck['step'],refinement=ck['refinement'],teacher_pairs=ck['teacher_pairs'],
                 anchored=evaluate(net,groups['test']),without=evaluate(net,groups['test'],False))
    print(results,flush=True)
    (out/'test.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--refine',action='store_true')
    train(p.parse_args().refine)

