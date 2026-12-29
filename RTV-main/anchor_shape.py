"""Compare independent sleeve silhouettes without replacing the student's RGB."""
from train_anchor import out,root,batches,tensors,torch,Anchored,rollout,np
from benchmark_trt_recurrent import RecurrentEngine
from anchored import blended_mask
import json

@torch.inference_mode()
def check():
    model=Anchored()
    model.load_state_dict(torch.load(out/'candidate.pt',map_location='cpu',weights_only=True)['model'])
    model.cuda().eval()
    plans=root/'RTV-main/checkpoints/public_v2/live'
    priors={k:RecurrentEngine((plans/(k+'.plan')).read_bytes(),['input','h'],['rgba','next_h'])
            for k in ('ivory','ruffle')}
    report={}
    groups=batches()
    for split in ('val','test'):
        scores=[]
        for row in groups[split]:
            ref,tone,x,_=tensors([row])
            mask=ref[0].amin(0).cpu().numpy()<228/127.5-1
            ys,xs=np.where(mask)
            short=len(xs)>0 and mask[ys.min()+int(.61*(ys.max()-ys.min()+1)):ys.max()+1].any(0).sum()<.77*(xs.max()-xs.min()+1)
            prior=priors['ruffle' if short else 'ivory']
            prior.reset()
            p=torch.stack([prior((f[:,:6]*2-1).contiguous())[:,3:].clone() for f in x.unbind(1)],1)*.5+.5
            a=rollout(model,ref,tone,x)[:,:,3:].sigmoid()
            m=x[:,:,9:]
            row_scores=[]
            deployed=blended_mask(a.flatten(0,1),p.flatten(0,1),x[:,:,:6].flatten(0,1)*2-1,short).view_as(a)
            for alpha in (a,p,.5*a+.5*p,.4*a+.6*p,torch.maximum(a,.75*p),deployed):
                iou=((alpha>.5)&(m>.5)).sum()/((alpha>.5)|(m>.5)).sum().clamp_min(1)
                row_scores.append(torch.stack((iou,(alpha-m).diff(dim=1).abs().mean())))
            scores.append(torch.stack(row_scores))
        report[split]=torch.stack(scores).mean(0).tolist()
        print(split,report[split],flush=True)
    (out/'shape.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':check()
