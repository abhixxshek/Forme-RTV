"""Evaluate the original upload path on the exact held-out clips."""
from train_anchor import *
from conditioned import Student
from student_detail import cv2
@torch.no_grad()
def baseline(rows):
    net=Student().eval()
    net.load_state_dict(torch.load(out.parent/'public_v2/best.pt',weights_only=True,map_location='cpu')['model'])
    net.cuda()
    values=[]
    for row in rows:
        refs,tones,x,_=tensors([row])
        arr=refs[0].permute(1,2,0).cpu().numpy()
        mask=arr.min(2)<228/127.5-1
        ys,xs=np.where(mask)
        short=len(xs)>0 and mask[ys.min()+int(.61*(ys.max()-ys.min()+1)):ys.max()+1].any(0).sum()<.77*(xs.max()-xs.min()+1)
        path=out.parent/'public_v2'/('ruffle.png' if short else 'ivory.png')
        prior,_=product(cv2.imread(str(path)))
        cond=.93*net.encode(prior[None].cuda())+.07*net.encode(refs)
        tone=refs[:,:,40:145,51:93].flatten(2).median(2).values[:,:,None,None]
        h=torch.zeros_like(cond)
        outputs=[]
        for frame in x.unbind(1):
            raw,h=net(frame[:,:6]*2-1,cond,h)
            a=raw[:,3:].sigmoid()
            rgb=raw[:,:3]
            mean=(rgb*a).sum((2,3),keepdim=True)/a.sum((2,3),keepdim=True).clamp_min(1)
            outputs.append(torch.cat(((tone+.8*(rgb-mean)).clamp(-1,1),a),1))
        y=torch.stack(outputs,1)
        a=y[:,:,3:]
        m=x[:,:,9:]
        iou=((a>.5)&(m>.5)).sum()/((a>.5)|(m>.5)).sum().clamp_min(1)
        mae=((y[:,:,:3]-x[:,:,6:9]*2+1).abs()*m).sum()/(3*m.sum()+1)
        values.append(torch.stack([iou,mae,(a-m).diff(dim=1).abs().mean()]))
    return torch.stack(values).mean(0).tolist()

if __name__=='__main__':
    data=batches()
    scores=baseline(data['test'])
    print(scores)
    (out/'baseline.json').write_text(json.dumps(scores))
    net=Anchored().cuda()
    rows=[r for r in data['train'] if r[3] is not None][:1]
    ref,tone,x,teachers=tensors(rows)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=rollout(net,ref,tone,x)
    loss=errors(y,x)+distill(y,x,teachers)+perceptual(feature_extractor(),y,x)+flow_error(y,x,torch.from_numpy(correspondence(rows[0][2]))[None].cuda())
    loss.backward()
    print('Backward OK',loss.item(),'anchor gradient',net.snapshot[-1].weight.grad.abs().mean().item())

