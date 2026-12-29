"""Measure held-out temporal residuals on the same buffered sequences."""
from train_public import t, torch, Student, looks, out, json
torch.set_num_threads(2)
@torch.no_grad()
def evaluate(checkpoint):
    net=Student().cuda().eval()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net.load_state_dict(saved['model'])
    metrics={}
    for name in looks:
        ref=t.image(out/(name+'.png'),(144,192))[None].cuda()
        clips=t.load(name,'val')[0]
        x=clips.permute(0,1,4,2,3).float()/127.5-1
        state=x.new_zeros(len(x),*t.STATE[1:])
        cond=net.encode(ref).expand(len(x),-1,-1,-1)
        outputs=[]
        for frame in x.unbind(1):
            y,state=net(frame[:,:6],cond,state)
            outputs.append(y)
        y=torch.stack(outputs,1)
        alpha=y[:,:,3:].sigmoid()
        target=(x[:,:,9:]+1)/2
        common=(target[:,1:]>.9)&(target[:,:-1]>.9)
        delta=(y[:,:,:3]-x[:,:,6:9]).diff(dim=1).abs()
        metrics[name]=dict(alpha_delta_error=(alpha-target).diff(dim=1).abs().mean().item(),
            fabric_delta_error=((delta*common).sum()/(3*common.sum()+1)).item(),
            iou=(((alpha>.5)&(target>.5)).sum()/((alpha>.5)|(target>.5)).sum()).item())
    return dict(step=saved['step'],metrics=metrics)
results={'baseline':evaluate(out.parent/'conditioned_v1/best.pt'),'tuned':evaluate(out/'best.pt')}
(out/'temporal.json').write_text(json.dumps(results,indent=2))
print(results)

