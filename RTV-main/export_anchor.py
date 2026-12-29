"""Verify TensorRT against PyTorch through a recurrent rollout including anchoring."""
from benchmark_trt_recurrent import build,RecurrentEngine
from anchored import Anchored,StreamingStep,STATE,torch
from train_anchor import out,batches,tensors
import json,time,hashlib

INPUTS=['input','h','anchor','cond','color']
OUTPUTS=['rgba','next_h','snapshot']
@torch.inference_mode()
def export():
    weights=out/'candidate.pt'
    digest=hashlib.sha256(weights.read_bytes()).hexdigest()
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    model=Anchored().eval()
    model.load_state_dict(ck['model'])
    wrapper=StreamingStep(model).eval()
    args=(torch.zeros(1,6,384,288),torch.zeros(STATE),torch.zeros(STATE),torch.zeros(STATE),torch.zeros(1,3,1,1))
    onnx=out/'step.onnx'
    previous=onnx.read_bytes() if onnx.exists() else None
    torch.onnx.export(wrapper,args,str(onnx),input_names=INPUTS,output_names=OUTPUTS,opset_version=17,dynamo=False)
    plan=out/'step.candidate'
    if not plan.exists() or previous!=onnx.read_bytes():
        build(onnx,plan,0)
    engine=RecurrentEngine(plan.read_bytes(),INPUTS,OUTPUTS)
    wrapper.cuda().eval()
    errors=[]
    for row in batches()['test'][::3]:
        refs,tone,x,_=tensors([row])
        cond=model.encode(refs)
        h=torch.zeros_like(cond)
        anchor=torch.zeros_like(cond)
        engine.reset()
        engine.buffers['cond'].copy_(cond)
        engine.buffers['color'].copy_(tone)
        for i,frame in enumerate(x.unbind(1)):
            pose=(frame[:,:6]*2-1).contiguous()
            expected,h,snap=wrapper(pose,h,anchor,cond,tone)
            actual=engine(pose)
            errors.append((actual-expected).abs().mean())
            if i==1:
                anchor=snap
                engine.buffers['anchor'].copy_(engine.buffers['snapshot'])
    errors=torch.stack(errors)
    if not errors.isfinite().all() or errors.max()>.02:raise ValueError(errors)
    print('Parity',len(errors),float(errors.mean()),float(errors.max()))
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(500):
        engine(pose)
    torch.cuda.synchronize()
    ms=(time.perf_counter()-start)*2
    print('GPU step only, ms',ms)
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Training changed the weights during export. Retry after it stops.')
    plan.replace(out/'step.plan')
    (out/'engine.json').write_text(json.dumps(dict(step=ck['step'],mae=float(errors.mean()),
        max_frame_mae=float(errors.max()),ms=ms,weights=digest,
        plan=hashlib.sha256((out/'step.plan').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':export()

