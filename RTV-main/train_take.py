"""Offline upper-body or ordered sequence training. Never publish smoke runs."""
from pathlib import Path
import json,os,random
import mirror_worker as rtv
from mirror_worker import cv2,np,torch
from options.train_options import TrainOptions
from model.pix2pixHD.models import create_model
from Datasets.upperbody_garment.upperbody_garment import UpperBodyGarment


class Windows(torch.utils.data.Dataset):
    def __init__(self,root,length=8):
        self.root=Path(root)
        meta=json.loads((self.root/'dataset_info.json').read_text())
        self.fps=meta['fps']
        self.windows=[]
        valid=set(meta['retained'])
        for i in sorted(valid):
            ids=list(range(i,i+length))
            if valid.issuperset(ids):
                self.windows.append(ids)
    def __len__(self):
        return len(self.windows)
    def __getitem__(self,index):
        pairs=[]
        for i in self.windows[index]:
            with np.load(self.root/f'{i:05d}.npz',allow_pickle=False) as sample:
                if sample['frame']!=i or abs(float(sample['time'])-i/self.fps)>1e-5:
                    raise ValueError('Frame/timestamp mismatch')
                pair=np.dstack([sample[k] for k in ('vm','dp','rgb','alpha')])
                assert pair.shape==(576,432,10)
                pairs.append(pair)
        data=torch.from_numpy(np.stack(pairs)).permute(0,3,1,2).contiguous().float()/127.5-1
        return data[:,:6].contiguous(),data[:,6:].contiguous()


def main():
    torch.set_num_threads(4)
    torch.hub.set_dir(str(Path('../training-data/hub').resolve()))
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    cfg=TrainOptions()
    cfg.initialize()
    cfg.parser.add_argument('--steps',type=int,default=0)
    cfg.parser.add_argument('--window',type=int,default=8)
    opt=cfg.parse(show_info=False)
    seq=opt.model=='pix2pixHD_RNN_RGBA'
    assert opt.model in ('pix2pixHD_RNN_RGBA','pix2pixHD_RGBA')
    assert opt.input_nc==6 and opt.output_nc==4 and not opt.no_vgg_loss
    if seq and (opt.window<2 or opt.batchSize!=1):
        raise ValueError('Use one window at a time, at least two frames')
    data=Windows(opt.dataset_path,opt.window) if seq else UpperBodyGarment(opt.dataset_path,opt.img_size)
    loader=torch.utils.data.DataLoader(data,batch_size=opt.batchSize,shuffle=True)
    device='cuda' if opt.gpu_ids else 'cpu'
    wrapper=create_model(opt)
    model=getattr(wrapper,'module',wrapper)
    print('training',device,len(data),opt.model,flush=True)
    dest=Path(opt.checkpoints_dir)/opt.name
    steps=0
    for epoch in range(1,opt.niter+opt.niter_decay+1):
        for batch in loader:
            if seq:
                x,y=batch
                model.reset()
            else:
                rgb,vm,dp,alpha=batch
                x,y=torch.cat((vm,dp),1),torch.cat((rgb,alpha),1)
            x,y=x.to(device),y.to(device)
            print('tensors',tuple(x.shape),tuple(y.shape),flush=True)
            model.optimizer_G.zero_grad(set_to_none=True)
            model.optimizer_D.zero_grad(set_to_none=True)
            losses,pred=(model.train_forward if seq else model)(x,y,infer=True)
            log=dict(zip(model.loss_names,losses))
            g=sum(v.mean() for k,v in log.items() if k.startswith('G_'))
            d=(log['D_real'].mean()+log['D_fake'].mean())*.5
            if not torch.isfinite(g+d):raise ValueError('Nonfinite losses')
            g.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.netG.parameters(),float('inf'),error_if_nonfinite=True)
            if not norm.item():raise ValueError('No generator gradient')
            model.optimizer_D.zero_grad(set_to_none=True)
            d.backward()
            torch.nn.utils.clip_grad_norm_(model.netD.parameters(),float('inf'),error_if_nonfinite=True)
            model.optimizer_G.step()
            model.optimizer_D.step()
            steps+=1
            record=dict(epoch=epoch,step=steps,grad=norm.item(),**{k:v.mean().item() for k,v in log.items()})
            print(record,flush=True)
            with (dest/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if steps==1 or steps%100==0:
                def image(t):
                    return ((t.detach().cpu().permute(1,2,0).numpy()+1)*127.5).clip(0,255).astype('uint8')
                rows=[]
                for xx,yy,pp in zip(x[0] if seq else x,y[0] if seq else y,pred[0] if seq else pred):
                    rows.append(np.hstack([image(xx[:3])[:,:,::-1],image(xx[3:]),image(yy[:3])[:,:,::-1],image(pp[:3])[:,:,::-1]]))
                cv2.imwrite(str(dest/f'preview-{steps}.jpg'),np.vstack(rows))
            if opt.steps and steps>=opt.steps:break
        for key,net in [('G',model.netG),('D',model.netD)]:
            path=dest/f'latest_net_{key}.pth'
            torch.save(net.state_dict(),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        model.netG.load_state_dict(torch.load(dest/'latest_net_G.pth',map_location=device,weights_only=True),strict=True)
        if opt.steps and steps>=opt.steps:break
        if epoch>opt.niter:model.update_learning_rate()


if __name__=='__main__':
    main()
