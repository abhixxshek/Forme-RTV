"""Full-width single-GPU recurrent run with exact eight-frame backpropagation."""
from train_take import Windows, TrainOptions, create_model, torch, np, cv2, Path, json
from torch.utils.checkpoint import checkpoint
import time, random, argparse
from torch.nn.functional import l1_loss

import os
ROOT=Path(os.getenv('RTV_DATASET','../training-data/seq_full'))
DEST=Path(os.getenv('RTV_OUTPUT','checkpoints/author_recurrent_v1'))
CUT=int(os.getenv('RTV_SPLIT','1920'))


def recurrent(g, images):
    def frame(x,*states):
        code=g.model_e(x)
        outputs=[]
        for i,cell in enumerate(g.rnn_model.cells):
            h,c=cell(code,*states[i*2:i*2+2])
            outputs.extend((h,c))
            code=h
        return (g.model_d(code),*outputs)
    states=[images.new_zeros((1,128,288,216),dtype=torch.bfloat16) for _ in range(4)]
    outputs=[]
    for x in images.split(1):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result,*states=checkpoint(frame,x,*states,use_reentrant=False,preserve_rng_state=False)
        outputs.append(result.float())
    return torch.cat(outputs)


def garment_detail_loss(prediction, target):
    rgb, reference = prediction[:, :3], target[:, :3]
    mask = (target[:, 3:4] > 0).to(rgb.dtype)
    # Match both albedo and local changes within the garment, so false
    # checkerboard texture costs loss without smoothing over real folds.
    residual = rgb - reference
    color = (residual.abs()*mask).sum() / (3*mask.sum()).clamp_min(1)
    horizontal = mask[..., 1:] * mask[..., :-1]
    vertical = mask[..., 1:, :] * mask[..., :-1, :]
    edge_x = ((residual[..., 1:]-residual[..., :-1]).abs()*horizontal).sum()
    edge_y = ((residual[..., 1:, :]-residual[..., :-1, :]).abs()*vertical).sum()
    edges = (edge_x+edge_y) / (3*(horizontal.sum()+vertical.sum())).clamp_min(1)
    # Compare luminance contrasts across a fold, inside fully visible cloth.
    gray=(residual[:,0:1]*.299+residual[:,1:2]*.587+residual[:,2:3]*.114)
    folds=gray.new_zeros(())
    for width in (5,13):
        mean=torch.nn.functional.avg_pool2d(gray,width,1,width//2)
        interior=torch.nn.functional.avg_pool2d(mask,width,1,width//2)>.999
        folds+=((gray-mean).abs()*interior).sum()/interior.sum().clamp_min(1)
    return color+edges+.5*folds


def update(m,x,y,detail_weight=0.0):
    # Accumulate loss gradients on the 4-channel outputs before a single
    # backprop through the whole ConvLSTM window. No hidden state detaches.
    m.optimizer_G.zero_grad(set_to_none=True)
    m.optimizer_D.zero_grad(set_to_none=True)
    pred=recurrent(m.netG,x)
    proxy=pred.detach().requires_grad_()
    totals=torch.zeros(7,device=x.device)
    n=len(x)
    for i in range(n):
        a,b,p=x[i:i+1],y[i:i+1],proxy[i:i+1]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            real=m.discriminate(a,b)
            fake=m.discriminate(a,p)
            d=(m.criterionGAN(real,True)+m.criterionGAN(fake,False))*.5
        (d/n).backward()
        m.netD.requires_grad_(False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=m.netD(torch.cat((a,p),1))
            adv=m.criterionGAN(out,True)
            scale=4*m.opt.lambda_feat/((m.opt.n_layers_D+1)*m.opt.num_D)
            feat=sum(l1_loss(f,r.detach()) for fs,rs in zip(out,real)
                     for f,r in zip(fs[:-1],rs[:-1]))*scale
            vgg=m.criterionVGG(p[:,:3]*.5+1,b[:,:3]*.5+1)*m.opt.lambda_feat
            mask=l1_loss(p[:,3:],b[:,3:])*m.opt.lambda_feat
        detail = garment_detail_loss(p,b)*detail_weight if detail_weight else p.new_zeros(())
        ((adv+feat+vgg+mask+detail)/n).backward()
        m.netD.requires_grad_(True)
        totals[:5]+=torch.stack([d,adv,feat,vgg,mask]).detach()/n
        totals[6]+=detail.detach()/n
        del real,fake,out
    for i in range(n-1):
        for channels in (slice(0,3),slice(3,4)):
            flow=m.temporal_loss(proxy[None,i:i+2,channels],y[None,i:i+2,channels])/(n-1)
            flow.backward()
            totals[5]+=flow.detach()
    pred.backward(proxy.grad)
    norm=torch.nn.utils.clip_grad_norm_(m.netG.parameters(),100,error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(m.netD.parameters(),100,error_if_nonfinite=True)
    if not norm.item() or not torch.isfinite(totals).all():raise ValueError('Invalid update')
    m.optimizer_D.step()
    m.optimizer_G.step()
    return pred.detach(),dict(zip(['D','GAN','feature','VGG','mask','flow','detail','grad'],totals.tolist()+[norm.item()]))


def save(model,step,seen,epoch):
    out=DEST/'resume.tmp'
    torch.save(dict(step=step,seen=sorted(seen),epoch=epoch,G=model.netG.state_dict(),D=model.netD.state_dict(),
                    optG=model.optimizer_G.state_dict(),optD=model.optimizer_D.state_dict()),out)
    out.replace(DEST/'resume.pt')
    output=DEST/'generator.tmp'
    torch.save(model.netG.state_dict(),output)
    output.replace(DEST/'latest_net_G.pth')
    print('Saved',step,flush=True)


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--steps',type=int,default=1)
    args.add_argument('--follow',action='store_true')
    args.add_argument('--epochs',type=int,default=1)
    args.add_argument('--initial-generator',type=Path)
    args=args.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.hub.set_dir(str(Path('../training-data/hub').resolve()))
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=TrainOptions().parse(save=False,use_default=True,show_info=False)
    cfg.model='pix2pixHD_RNN_RGBA'
    cfg.input_nc,cfg.output_nc,cfg.batchSize=6,4,1
    cfg.name=DEST.name
    cfg.resize_or_crop='none'
    torch.backends.cudnn.benchmark=False
    DEST.mkdir(exist_ok=True)
    (DEST/'config.json').write_text(json.dumps(vars(cfg),indent=2))
    m=create_model(cfg).module
    for opt in (m.optimizer_G,m.optimizer_D):
        for group in opt.param_groups:group['foreach']=False
    print(torch.cuda.get_device_name(),sum(t.numel() for t in m.netG.parameters()),'generator weights',flush=True)
    step,seen,epoch=0,set(),1
    if (DEST/'resume.pt').exists():
        s=torch.load(DEST/'resume.pt',map_location='cpu',weights_only=True)
        for key,net in [('G',m.netG),('D',m.netD),('optG',m.optimizer_G),('optD',m.optimizer_D)]:
            net.load_state_dict(s[key])
        step,seen=s['step'],set(s['seen'])
        epoch=s.get('epoch',1)
        del s
    elif args.initial_generator:
        weights=torch.load(args.initial_generator,map_location='cpu',weights_only=True)
        m.netG.load_state_dict(weights,strict=True)
        del weights
        print('Starting from pretrained garment',args.initial_generator,flush=True)
    saved_step=step
    while step<args.steps:
        dataset=Windows(ROOT,8)
        valid=[i for i,w in enumerate(dataset.windows) if w[0]%8==0 and w[-1]<CUT and w[0] not in seen]
        if not valid:
            meta=json.loads((ROOT/'dataset_info.json').read_text())
            if len(meta['retained'])+len(meta['skipped'])>=CUT:
                if not seen or epoch>=args.epochs:break
                epoch+=1
                seen.clear()
                print('Starting epoch',epoch,flush=True)
                continue
            if not args.follow:break
            if (ROOT/'prep_failed').exists():break
            time.sleep(5)
            continue
        idx=random.Random(step).choice(valid)
        first=dataset.windows[idx][0]
        x,y=dataset[idx]
        start=time.perf_counter()
        pred,stats=update(m,x.cuda(),y.cuda(),detail_weight=2.0 if epoch>1 else 1.0)
        step+=1
        seen.add(first)
        stats.update(step=step,epoch=epoch,frame=first,seconds=time.perf_counter()-start,
                     peakGB=torch.cuda.max_memory_allocated()/1e9)
        print(stats,flush=True)
        with (DEST/'progress.jsonl').open('a') as log:log.write(json.dumps(stats)+'\n')
        if step==1 or step%20==0 or step==args.steps:
            save(m,step,seen,epoch)
            saved_step=step
            rows=[]
            for j in (0,3,7):
                def rgb(t):return ((t[:3].permute(1,2,0).cpu().numpy()[:,:,::-1]+1)*127.5).clip(0,255).astype('uint8')
                rows.append(np.hstack((rgb(y[j]),rgb(pred[j]))))
            cv2.imwrite(str(DEST/f'step-{step}.jpg'),np.vstack(rows))
    if step!=saved_step:save(m,step,seen,epoch)


if __name__=='__main__':main()
