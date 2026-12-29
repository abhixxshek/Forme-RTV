"""Train the shared student. Teacher pixels never supervise the background or silhouette."""
from student_data import *
from conditioned import Student, STATE, torch, F
import time, argparse, random

def image(path,size):
    im=cv2.imread(str(path))
    if im is None: raise FileNotFoundError(path)
    return torch.from_numpy(cv2.resize(im,size,interpolation=cv2.INTER_AREA)[:,:,::-1].copy()).permute(2,0,1).float()/127.5-1

def load(name,phase):
    path=OUT/f'{name}-{phase}.bin'
    ids=json.loads(path.with_suffix('.json').read_text())
    return torch.from_numpy(np.fromfile(path,np.uint8).reshape(len(ids),4,384,288,10)).cuda(),ids

def loss(net,batch,refs,teachers,aligned,swap=False):
    x=batch.permute(0,1,4,2,3).float()/127.5-1
    if swap:
        x=x.flip(0)
    n=len(x)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        cond=net.encode(refs)
        h=x.new_zeros(n,*STATE[1:],dtype=cond.dtype)
        seq=[]
        for frame in x.unbind(1):
            yp,h=net(frame[:,:6],cond,h)
            seq.append(yp)
    out=torch.stack(seq,1).float()
    pred=out[:,:,:3]
    alpha=out[:,:,3:4].sigmoid()
    rgb=x[:,:,6:9]
    target=(x[:,:,9:]+1)*.5
    parts=x[:,:,3:6]
    arm=(parts.amax(2,keepdim=True)!=parts.amin(2,keepdim=True)).float()
    if swap:
        # Weak labels on the other wearer. Preserve observed torso support,
        # use the visible upper arm for a short sleeve and exclude both hands.
        r,g,b=parts.unbind(2)
        hand=(((r>0)&(b>0)&(g<0))|((r<0)&(b<0)&(g>0))).unsqueeze(2)
        lower=((g>0)&((r>0)!=(b>0))).unsqueeze(2)
        surface=arm*(~hand)
        surface[1]*=(~lower[1])
        def dilate(a):return F.max_pool2d(a.flatten(0,1),7,1,3).view_as(a)
        support=target*(1-dilate(arm))
        target=torch.maximum(support,dilate(surface))*(~hand)
        target[1]*=(~lower[1])
        weighted=1+1.5*arm
        shape=(F.binary_cross_entropy_with_logits(out[:,:,3:],target,reduction='none')*weighted).mean()
        fg=(teachers.amax(1,keepdim=True)>-.98).float()
        tone=(teachers*fg).sum((2,3))/fg.sum((2,3)).clamp_min(1)
        chroma=((pred-tone[:,None,:,None,None]).abs()*target).sum()/(target.sum()*3+1)
        total=shape+.45*chroma
        return total,torch.stack([shape,chroma]).detach()
    edge=F.max_pool2d(target.flatten(0,1),5,1,2)+F.max_pool2d(-target.flatten(0,1),5,1,2)
    weight=1+arm*1.8+edge.view_as(target)*3
    if teachers is None:
        # Prioritize sleeve junctions around the upper third of each visible garment.
        rows=torch.arange(target.shape[-2],device=x.device).view(1,1,1,-1,1)
        visible=target.amax(-1,keepdim=True)>.5
        top=torch.where(visible,rows,target.shape[-2]).amin(-2,keepdim=True)
        bottom=torch.where(visible,rows,0).amax(-2,keepdim=True)
        shoulder=(rows>=top)&(rows<top+.35*(bottom-top))
        weight=weight+shoulder*(target+edge.view_as(target))*1.5+arm*.6
    mask=(F.binary_cross_entropy_with_logits(out[:,:,3:],target,reduction='none')*weight).mean()
    dice=1-2*(alpha*target).sum()/(alpha.sum()+target.sum()+1)
    valid=target*weight
    def mean(t,w):
        return (t.abs()*w).sum()/(t.shape[2]*w.sum()+1)
    err=pred-rgb
    color=mean(err,valid)
    detail=sum(mean(err.diff(dim=d),valid.narrow(d,1,valid.size(d)-1)*target.narrow(d,0,target.size(d)-1)) for d in (-1,-2))
    temporal=mean(err.diff(dim=1),valid[:,1:]*target[:,:-1])+((alpha-target).diff(dim=1).abs()*weight[:,1:]).mean()
    if teachers is None:
        total=2*mask+2*dice+3*color+1.7*detail+1.4*temporal
        return total,torch.stack((mask,dice,color,detail,temporal)).detach()
    # FASHN keyframes supply aligned soft targets. Suppress hallucinated changes.
    keep=(teachers.amax(1,keepdim=True)>-.98)*target[:,0]*aligned[:,None,None,None]
    keep=keep*torch.exp(-3*(teachers-rgb[:,0]).abs().mean(1,keepdim=True))
    kd=((pred[:,0]-teachers).abs()*keep).sum()/(3*keep.sum()+1)
    # Distill garment color statistics on other poses without copying the teacher's pose.
    fg=(teachers.amax(1,keepdim=True)>-.98).float()
    tone=(teachers*fg).sum((2,3))/fg.sum((2,3)).clamp_min(1)
    estimated=(pred*target).sum((3,4))/target.sum((3,4)).clamp_min(1)
    style=F.l1_loss(estimated,tone[:,None].expand_as(estimated))
    total=2*mask+2*dice+3*color+1.5*detail+.8*temporal+.7*kd+.2*style
    return total,torch.stack((mask,dice,color,detail,temporal,kd,style)).detach()

@torch.no_grad()
def validate(net,refs,validation,save=False):
    net.eval()
    rows=[]
    metrics=[]
    for k,clips in enumerate(validation):
        scores=[]
        for start in range(0,len(clips),4):
            x=clips[start:start+4].permute(0,1,4,2,3).float()/127.5-1
            h=x.new_zeros(len(x),*STATE[1:])
            cond=net.encode(refs[k:k+1]).expand(len(x),-1,-1,-1)
            for j in range(4):
                frame=x[:,j]
                out,h=net(frame[:,:6],cond,h)
                truth=frame[:,9:]>0
                pred=out[:,3:]>0
                arms=frame[:,3:6].amax(1,True)!=frame[:,3:6].amin(1,True)
                def iou(region):
                    return ((truth&pred)&region).sum() / (((truth|pred)&region).sum().clamp_min(1))
                mae=((out[:,:3]-frame[:,6:9]).abs()*truth).sum()/(3*truth.sum()+1)
                scores.append(torch.stack((iou(True),iou(arms),mae)))
                if save and j==3 and start in (0,8):
                    def show(t):
                        return ((t[0].permute(1,2,0).cpu().numpy()[:,:,::-1]+1)*127.5).clip(0,255).astype('uint8')
                    rows.append(np.hstack((show(frame[:,6:9]),show(torch.where(pred,out[:,:3],-1))))[32:250])
        metrics.append(torch.stack(scores).mean(0).tolist())
    if save:cv2.imwrite(str(OUT/'validation.jpg'),np.vstack(rows))
    net.train()
    return metrics

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=1500)
    args=parser.parse_args()
    torch.manual_seed(72)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=True
    net=Student().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    step=0
    best=-1e6
    if (OUT/'resume.pt').exists():
        ck=torch.load(OUT/'resume.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step,best=ck['step'],ck['best']
    refs=[]; teachers=[]; train=[]; val=[]; aligned=[]
    for name,seq,cut,ref,i in SETS:
        refs.append(image(OUT/(name+'.png'),(144,192)))
        for _ in range(60):
            if (OUT/f'{name}-{i}.png').exists():break
            time.sleep(2)
        guide=image(OUT/f'{name}-{i}.png',SIZE)
        clips,ids=load(name,'train')
        guide[:,clips[ids.index(i),0,:,:,9].cpu()<220]=-1
        teachers.append(guide)
        train.append(clips)
        aligned.append(ids.index(i))
        val.append(load(name,'val')[0])
    refs=torch.stack(refs).cuda()
    teachers=torch.stack(teachers).cuda()
    print(torch.cuda.get_device_name(),sum(p.numel() for p in net.parameters()),'params',flush=True)
    t=time.perf_counter()
    for s in range(step+1,args.steps+1):
        rng=random.Random(s)
        use=s%8==0
        ids=aligned if use else [rng.randrange(len(data)) for data in train]
        batch=torch.stack([data[i] for data,i in zip(train,ids)])
        # Exercise the conditioning path even though only two recorded looks are available.
        aligned_mask=torch.tensor([a==i for a,i in zip(aligned,ids)],device='cuda')
        opt.param_groups[0]['lr']=.002 if s<600 else (.0008 if s<1200 else .0003)
        opt.zero_grad(set_to_none=True)
        total,parts=loss(net,batch,refs,teachers,aligned_mask,swap=s>1200 and s%4==1)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step()
        if s==1 or s%40==0:
            print(s,round(total.item(),4),[round(v,4) for v in parts.tolist()],round(time.perf_counter()-t,2),flush=True)
        if s%200==0 or s==args.steps or s==40:
            scores=validate(net,refs,val,True)
            score=sum(a+.2*b-.5*c for a,b,c in scores)
            print('validation',s,scores,flush=True)
            with (OUT/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=s,scores=scores))+'\n')
            if score>best:
                best=score
                torch.save(dict(model=net.state_dict(),step=s,scores=scores),OUT/'best.tmp')
                (OUT/'best.tmp').replace(OUT/'best.pt')
                (OUT/'best.jpg').write_bytes((OUT/'validation.jpg').read_bytes())
            torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),step=s,best=best),OUT/'resume.tmp')
            (OUT/'resume.tmp').replace(OUT/'resume.pt')
            if (OUT/'stop').exists():break
if __name__=='__main__':main()
