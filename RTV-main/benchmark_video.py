"""Time fresh pose estimation through alpha composition on consecutive video frames."""
from benchmark_recurrent import Streaming, DEST, RNNGenerator, get_norm_layer
from prepare_take import (SMPL_Regressor, FullBodySMPL, DensePoseExtractor,
                          TemporalSmoothing, IUV2SSDP, torch, cv2, np)
from time import perf_counter
from pathlib import Path
import argparse


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    if args.plan:
        from benchmark_trt_recurrent import RecurrentEngine
        graph = RecurrentEngine(args.plan.read_bytes())
    else:
        net=RNNGenerator(6,4,64,4,9,get_norm_layer('instance'))
        net.load_state_dict(torch.load(DEST/'latest_net_G.pth',map_location='cpu',weights_only=True))
        graph=Streaming(net.eval().half().cuda())
    smpl=SMPL_Regressor(use_bev=True,fix_body=True)
    dp=DensePoseExtractor()
    body=FullBodySMPL()
    smooth=TemporalSmoothing(c=.9)
    cam=cv2.VideoCapture('../training-data/take.mp4')
    if not cam.set(cv2.CAP_PROP_POS_FRAMES,1920):raise ValueError('Video seek failed')
    costs=[]
    misses=0
    for i in range(108):
        if i==8:
            torch.cuda.synchronize()
            begin=perf_counter()
        t0=perf_counter()
        ok,frame=cam.read()
        if not ok:raise IOError('Video decode failed')
        h=720
        w=round(frame.shape[1]*h/frame.shape[0])
        frame=cv2.resize(frame,(w,h))
        t1=perf_counter()
        params=smpl.forward(frame,False)
        t2=perf_counter()
        iuv=dp.get_IUV(frame) if params is not None else None
        t3=perf_counter()
        if iuv is None:
            graph.reset()
            smooth=TemporalSmoothing(c=.9)
            if i>=8:misses+=1
            continue
        vertices=torch.from_numpy(smpl.get_raw_verts(params))
        vm=body.render(vertices,height=h,width=w)
        affine,_=smpl.get_fullbody_trans2roi(params,s=1.4,new_h=576,new_w=432)
        affine,_=smooth(affine)
        def crop(a):
            return cv2.warpAffine(a,affine,(432,576),flags=cv2.INTER_NEAREST)
        pair=np.dstack((crop(vm)[:,:,::-1],IUV2SSDP(crop(iuv))))
        x=torch.from_numpy(pair).permute(2,0,1).unsqueeze(0)
        t4=perf_counter()
        rgba=graph((x.cuda().float()/127.5-1).half())[0].permute(1,2,0).float().cpu().numpy()
        t5=perf_counter()
        rgb=(rgba+1)*.5
        rgb[:,:,:3]*=rgb[:,:,3:]
        layer=cv2.warpAffine(rgb,affine,(w,h),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        preview=(frame*(1-layer[:,:,3:])+255*layer[:,:,2::-1]).clip(0,255).astype(np.uint8)
        if i>=8:costs.append(np.diff([t0,t1,t2,t3,t4,t5,perf_counter()])*1000)
    torch.cuda.synchronize()
    elapsed=perf_counter()-begin
    cam.release()
    if not costs:raise RuntimeError('No tracked frames')
    print('720 high video to alpha composite FPS',round(len(costs)/elapsed,2),
          'fresh neural frames',len(costs),'misses',misses,'p95 tracked ms',
          round(np.percentile(np.sum(costs,axis=1),95),2))
    print('Host stage means ms',dict(zip(['decode','SMPL','DensePose','VM and crop',
          'generator and transfers','blend'],np.mean(costs,axis=0).round(2).tolist())))
    output = 'video-probe-tensorrt.jpg' if args.plan else 'video-probe.jpg'
    cv2.imwrite(str(DEST/output),preview)


if __name__=='__main__':main()
