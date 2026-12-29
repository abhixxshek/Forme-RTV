"""Unseen time windows, reference-swap ablation and long-state stability."""
from train_student import *

@torch.inference_mode()
def evaluate():
    torch.set_num_threads(3)
    net=Student()
    ck=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['model'])
    net.cuda().eval()
    refs=[net.encode(image(OUT/(name+'.png'),(144,192))[None].cuda()) for name,*_ in SETS]
    rows=[]
    stats={}
    for k,(name,*_) in enumerate(SETS):
        clips=load(name,'val')[0]
        changes=[]
        correct=[]
        wrong=[]
        for b in range(0,len(clips),4):
            x=clips[b:b+4].permute(0,1,4,2,3).float()/127.5-1
            preds=[]
            for r in (k,1-k):
                h=x.new_zeros(len(x),*STATE[1:])
                for j in range(4):
                    p,h=net(x[:,j,:6],refs[r].expand(len(x),-1,-1,-1),h)
                preds.append(p)
            gt=x[:,-1,6:9]
            mask=x[:,-1,9:]>0
            def dist(a,b):return (((a-b).abs()*mask).sum()/(3*mask.sum()+1)).item()
            changes.append(dist(preds[0][:,:3],preds[1][:,:3]))
            correct.append(dist(preds[0][:,:3],gt))
            wrong.append(dist(preds[1][:,:3],gt))
            if b in [0,8]:
                def show(z):
                    rgb=torch.where(z[0,3:]>0,z[0,:3],-1)
                    return ((rgb.permute(1,2,0).cpu().numpy()[:,:,::-1]+1)*127.5).clip(0,255).astype('uint8')[36:255]
                rows.append(np.hstack([show(x[:,-1,6:]),show(preds[0]),show(preds[1])]))
        h=x.new_zeros(STATE)
        for j in range(128):
            p,h=net(x[:1,j%4,:6],refs[k],h)
        assert torch.isfinite(p).all() and torch.isfinite(h).all()
        stats[name]=dict(correct_mae=np.mean(correct),swapped_mae=np.mean(wrong),output_delta=np.mean(changes),
                         long_state_max=h.abs().max().item())
    cv2.imwrite(str(OUT/'swap.jpg'),np.vstack(rows))
    print(ck['step'],stats)
    (OUT/'swap.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':evaluate()
