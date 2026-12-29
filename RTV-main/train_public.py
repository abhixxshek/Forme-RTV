"""Fine tune a separate recurrent student on reviewed upper-body sequences."""
import train_student as t
from train_student import torch,Student,cv2,np,json,random,time
from student_data import DATA,SIZE,sample
import export_student as ex
from pathlib import Path
out=Path(__file__).resolve().parent/'checkpoints/public_v2'
out.mkdir(exist_ok=True)
t.OUT=ex.OUT=out
looks={'onyx':('eevee/00001',80),'ruffle':('vivid/1215408',296),'ivory':('eevee/00002',88)}
ex.SETS=[(name,) for name in looks]

def cache(name,path,cut):
    folder=DATA/path
    seq=folder/'seq'
    kept=set(json.loads((seq/'dataset_info.json').read_text())['retained'])
    ref=folder/('garment.png' if name!='ruffle' else 'images_1215408_in_xl.jpg')
    im=cv2.imread(str(ref))
    cv2.imwrite(str(out/(name+'.png')),cv2.resize(im,(432,576),interpolation=cv2.INTER_AREA))
    for phase in ['train','val']:
        starts=[]
        dest=out/f'{name}-{phase}.bin'
        with dest.open('wb') as f:
            for i in sorted(kept):
                if i%4 or not set(range(i,i+4))<=kept:continue
                if name=='ruffle' and not (8<=i<=92 or 220<=i<=312):continue
                if name=='ruffle' and 24<=i<=56:
                    if phase!='val' or i<32 or i>48:continue
                elif not (i+3<cut if phase=='train' else i>=cut+8):continue
                frames=[]
                for j in range(i,i+4):
                    with sample(seq,j) as z:
                        a=z['alpha']
                        x,y,w,h=cv2.boundingRect(a)
                        if not 4500<np.count_nonzero(a)<90000 or y<5 or y+h>400 or w<50:break
                        frames.append(np.dstack([cv2.resize(z[key],SIZE,interpolation=cv2.INTER_NEAREST if key in ('vm','dp') else cv2.INTER_AREA) for key in ('vm','dp','rgb','alpha')]))
                if len(frames)==4:
                    np.stack(frames).tofile(f)
                    starts.append(i)
        print(name,phase,starts,flush=True)
        assert starts, name
        dest.with_suffix('.json').write_text(json.dumps(starts))

def main(steps=1600):
    torch.set_num_threads(3)
    for name,args in looks.items():cache(name,*args)
    net=Student().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,fused=True)
    resume=out/'resume.pt'
    ck=torch.load(resume if resume.exists() else out.parent/'conditioned_v1/best.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(ck['model'])
    start=0
    if resume.exists():
        opt.load_state_dict(ck['opt'])
        start=ck['step']
    refs=torch.stack([t.image(out/(n+'.png'),(144,192)) for n in looks]).cuda()
    train=[t.load(n,'train')[0] for n in looks]
    val=[t.load(n,'val')[0] for n in looks]
    print(torch.cuda.get_device_name(),flush=True)
    begin=time.monotonic()
    best=ck['best'] if start else -100
    for s in range(start,steps+1):
        if s>start:
            rng=random.Random(s)
            batch=torch.stack([a[rng.randrange(len(a))] for a in train])
            opt.param_groups[0]['lr']=.0005 if s<600 else (.0002 if s<1200 else .00008)
            opt.zero_grad(set_to_none=True)
            loss,parts=t.loss(net,batch,refs,None,None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
            opt.step()
            if s%20==0:print(s,loss.item(),parts.tolist(),round(time.monotonic()-begin,2),flush=True)
        if s%40==0 or s==steps or (out/'stop').exists():
            metrics=t.validate(net,refs,val,True)
            score=sum(a+.25*b-.6*c for a,b,c in metrics)
            print('validation',s,metrics,flush=True)
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=s,scores=metrics))+'\n')
            if score>best:
                best=score
                torch.save(dict(model=net.state_dict(),step=s,scores=metrics),out/'best.pt')
                (out/'best.jpg').write_bytes((out/'validation.jpg').read_bytes())
            torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),step=s,best=best),out/'resume.tmp')
            (out/'resume.tmp').replace(resume)
            if (out/'stop').exists():return False
    return True

if __name__=='__main__':
    if main():
        torch.cuda.empty_cache()
        ex.main(level=3)

