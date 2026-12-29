"""Prepare one take from a verified local video and a matching PNG tar."""
import argparse, json, tarfile
from pathlib import Path
import mirror_worker as rtv
from mirror_worker import np, torch, cv2
from SMPL.smpl_regressor import SMPL_Regressor
from SMPL.upperbody_smpl.UpperBody import UpperBodySMPL
from SMPL.fullbody_smpl.FullBody import FullBodySMPL
from util.cv2_trans_util import TemporalSmoothing
from util.densepose_util import IUV2SSDP
from model.DensePose.densepose_extractor import DensePoseExtractor


@torch.inference_mode()
def generate(args):
    cam=cv2.VideoCapture(str(args.video))
    count=int(cam.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cam.get(cv2.CAP_PROP_FPS)
    if not count or not fps:
        raise ValueError("Missing video or timestamps")
    seq=args.sequence
    target=args.out
    target.mkdir(parents=True,exist_ok=args.resume)
    if args.gpu_cap:
        torch.cuda.set_per_process_memory_fraction(args.gpu_cap)
    with tarfile.open(args.tar) as archive:
        members=sorted((m for m in archive if m.isfile() and m.name.endswith('.png')),key=lambda m:m.name)
        numbers=[int(Path(m.name).stem) for m in members]
        if len(numbers)!=count or numbers!=list(range(count)):
            raise ValueError("Mask numbering or count mismatch")
        print('frames',count,'fps',fps,'masks',len(numbers),flush=True)
        smpl=SMPL_Regressor(use_bev=True,fix_body=True)
        dp=DensePoseExtractor()
        body=FullBodySMPL() if seq else UpperBodySMPL()
        smooth=TemporalSmoothing(c=.9)
        meta=dict(take=args.video.stem, fps=fps, sequence=seq, retained=[], skipped=[], count=count)
        manifest=target/'dataset_info.json'
        def publish():
            tmp=manifest.with_suffix('.tmp')
            tmp.write_text(json.dumps(meta,indent=2))
            tmp.replace(manifest)
        start=0
        if args.resume and manifest.exists():
            saved=json.loads(manifest.read_text())
            assert seq and all(saved[k]==meta[k] for k in ('take','fps','sequence','count'))
            meta=saved
            start=len(meta['retained'])+len(meta['skipped'])
            if start-1 in meta['retained']:
                with np.load(target/f'{start-1:05d}.npz') as prev:
                    smooth.past_trans=prev['affine']
            if not cam.set(cv2.CAP_PROP_POS_FRAMES,start):raise ValueError('Cannot seek')
        for i,m in enumerate(members):
            if i<start:continue
            if i>=args.limit: break
            ok,bgr=cam.read()
            if not ok: raise ValueError(f"Decode failed at frame {i}")
            mask=cv2.imdecode(np.frombuffer(archive.extractfile(m).read(),np.uint8),-1)
            if mask is None or mask.shape!=(*bgr.shape[:2],4):
                raise ValueError(f"Invalid alpha at frame {i}")
            low,high,*_=cv2.minMaxLoc(mask[:,:,3])
            if low>127 or high<=127:
                meta['skipped'].append(i)
                smooth=TemporalSmoothing(c=.9)
                continue
            h=min(3072,bgr.shape[0])
            w=round(bgr.shape[1]*h/bgr.shape[0])
            bgr=cv2.resize(bgr,(w,h))
            alpha=cv2.resize(mask[:,:,3],(w,h))
            meta.update(height=h,width=w)
            view=cv2.resize(bgr,(1024*w//h,1024))
            if seq:
                params=smpl.forward(bgr,False)
            else:
                params,affine,_=smpl.forward(bgr,True,size=1.45,roi_img_size=1024)
            iuv=dp.get_IUV(bgr if seq else view) if params is not None else None
            if iuv is None:
                meta['skipped'].append(i)
                smooth=TemporalSmoothing(c=.9)
                continue
            vertices=torch.from_numpy(smpl.get_raw_verts(params))
            vm=body.render(vertices,height=h if seq else 1024,width=w if seq else view.shape[1])
            bgr[alpha<127]=0
            stem=str(target/f'{i:05d}')
            if seq:
                affine,_=smpl.get_fullbody_trans2roi(params,s=1.4,new_h=576,new_w=432)
                affine,_=smooth(affine)
                def crop(a,method=cv2.INTER_NEAREST):
                    return cv2.warpAffine(a,affine,(432,576),flags=method)
                np.savez(stem+'.npz',vm=crop(vm)[:,:,::-1],dp=IUV2SSDP(crop(iuv)),
                         rgb=crop(bgr,cv2.INTER_LINEAR)[:,:,::-1],alpha=crop(alpha),
                         frame=i,time=i/fps,affine=affine)
            else:
                for key,img in [('_garment.jpg',cv2.warpAffine(bgr,affine,(1024,1024))),
                                ('_vm.jpg',vm),('_mask.png',alpha)]:
                    if not cv2.imwrite(stem+key,img):raise IOError(stem)
                np.save(stem+'_iuv.npy',iuv)
                np.save(stem+'_trans2roi.npy',affine)
            meta['retained'].append(i)
            if i%10==0:
                publish()
                print('frame',i,flush=True)
        if not meta['retained']:raise ValueError('No retained samples')
        publish()
    cam.release()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    parser.add_argument('tar',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--sequence',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--gpu-cap',type=float)
    parser.add_argument('--limit',type=int,default=100)
    torch.set_num_threads(4)
    generate(parser.parse_args())
