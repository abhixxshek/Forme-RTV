"""Strict recurrent checkpoint test on contiguous precomputed VM/SSDP inputs."""
from train_full import ROOT, DEST
from train_take import torch, np, cv2, json, Windows
from model.pix2pixHD.networks import RNNGenerator, get_norm_layer
import argparse,time


class Streaming:
    """One stream per subject. Reset at selection changes or tracking breaks."""
    def __init__(self, net):
        self.g=net.half().to(memory_format=torch.channels_last)
        self.input=torch.zeros(1,6,576,432,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        self.states=[torch.zeros(1,128,288,216,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last) for _ in range(4)]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.output=self.forward()
        self.reset()

    def forward(self):
        code=self.g.model_e(self.input)
        for i,cell in enumerate(self.g.rnn_model.cells):
            h,c=self.states[2*i:2*i+2]
            code,new=cell(code,h,c)
            h.copy_(code)
            c.copy_(new)
        return self.g.model_d(code)

    def reset(self):
        for state in self.states:state.zero_()

    def __call__(self,x):
        self.input.copy_(x)
        self.graph.replay()
        return self.output


@torch.inference_mode()
def run(start,n):
    ds=Windows(ROOT,1)
    ids={w[0]:i for i,w in enumerate(ds.windows)}
    selected=[k for k in range(start,start+n) if k in ids]
    assert len(selected)>=8
    samples=[ds[ids[k]] for k in selected]
    net=RNNGenerator(6,4,64,4,9,get_norm_layer('instance'))
    net.load_state_dict(torch.load(DEST/'latest_net_G.pth',weights_only=True,map_location='cpu'),strict=True)
    net.cuda().eval()
    def measure(op,reset,each=False):
        reset()
        torch.cuda.synchronize()
        start_time=time.perf_counter()
        out=[]
        for i,(x,y) in enumerate(samples):
            if each or (i and selected[i]!=selected[i-1]+1):reset()
            out.append(op(x.cuda()).float().cpu())
        fps=len(out)/(time.perf_counter()-start_time)
        p=torch.cat(out)
        assert torch.isfinite(p).all()
        truth=torch.cat([y for _,y in samples])
        a,b=p[:,3]>0,truth[:,3]>0
        print('frames',len(out),'generator FPS',round(fps,2),'mask IoU',round(float((a&b).sum()/(a|b).sum()),4),
              'foreground MAE',round(float(((p[:,:3]-truth[:,:3]).abs()*b[:,None]).sum()/(3*b.sum())),4),flush=True)
        return p
    net.inference_forward(samples[0][0].cuda())
    print('FP32 recurrent')
    ref=measure(net.inference_forward,net.reset)
    net.reset()
    graph=Streaming(net)
    print('FP16 CUDA graph recurrent')
    fast=measure(graph,graph.reset)
    print('mean absolute difference',float((ref-fast).abs().mean()))
    # Stage distinct inputs once. Only time the recurrent GPU work, including
    # the static input copy. The live pipeline still needs pose and compositing.
    staged=[x.to(device='cuda',dtype=torch.float16,memory_format=torch.channels_last)
            for x,_ in samples]
    times=[]
    for _ in range(3):
        graph.reset()
        events=[torch.cuda.Event(enable_timing=True) for _ in range(len(staged)+1)]
        events[0].record()
        for i,x in enumerate(staged):
            if i and selected[i]!=selected[i-1]+1:graph.reset()
            graph(x)
            events[i+1].record()
        events[-1].synchronize()
        times.extend(a.elapsed_time(b) for a,b in zip(events,events[1:]))
    print('GPU resident generator only FPS',round(1000/np.mean(times),2),
          'p95 ms',round(np.percentile(times,95),2),flush=True)
    del staged
    print('FP16 reset every frame')
    separate=measure(graph,graph.reset,True)
    assert torch.equal(fast[0],separate[0])
    # Compare alpha changes with real motion. Never bridge a tracking break.
    for label,pred in [('recurrent',fast),('reset',separate)]:
        errors=[]
        for i in range(1,len(samples)):
            if selected[i]!=selected[i-1]+1:continue
            target=samples[i][1][0,3]-samples[i-1][1][0,3]
            errors.append(float((pred[i,3]-pred[i-1,3]-target).abs().mean())*.5)
        if errors:print(label,'alpha change MAE',round(np.mean(errors),6),flush=True)
    def image(t):
        px=t[:3]*((t[3]+1)*.5)
        return ((px.permute(1,2,0).numpy()[:,:,::-1]+1)*127.5).clip(0,255).astype('uint8')
    rows=[np.hstack([image(samples[i][1][0]),image(ref[i]),image(fast[i]),image(separate[i])])
          for i in np.linspace(0,len(ref)-1,3,dtype=int)]
    cv2.imwrite(str(DEST/f'comparison-{start}.jpg'),np.vstack(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=1920)
    p.add_argument('--count',type=int,default=216)
    p.add_argument('--skip-video',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    run(args.start,args.count)
    if not args.skip_video and args.start==1920 and args.count==216:
        import subprocess,sys,gc
        gc.collect()
        torch.cuda.empty_cache()
        print('Testing fresh pose through compositing',flush=True)
        subprocess.run([sys.executable,'-u','benchmark_video.py'],check=True)
