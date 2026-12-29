"""Export two fixed-reference TensorRT engines from a single conditioned checkpoint."""
from benchmark_trt_recurrent import build,RecurrentEngine
from train_student import image,load
from student_data import OUT,SETS,SIZE,cv2,np,json
from conditioned import torch,Student,FrozenLook,STATE
import time
NAMES=['input','h']
OUTPUTS=['rgba','next_h']

def main(level=0):
    torch.set_num_threads(3)
    saved=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
    student=Student().eval()
    student.load_state_dict(saved['model'])
    live=OUT/"live"
    live.mkdir(exist_ok=True)
    report=dict(step=saved['step'],validation=saved['scores'])
    for name,*_ in SETS:
        net=FrozenLook(student,image(OUT/(name+'.png'),(144,192))[None]).eval()
        onnx=live/(name+'.onnx')
        previous=onnx.read_bytes() if onnx.exists() else None
        torch.onnx.export(net,(torch.zeros(1,6,384,288),torch.zeros(STATE)),str(onnx),input_names=NAMES,
                          output_names=OUTPUTS,opset_version=17,dynamo=False)
        plan=live/(name+'.candidate')
        if not plan.exists() or previous!=onnx.read_bytes():build(onnx,plan,level)
        with torch.no_grad():
            trt=RecurrentEngine(plan.read_bytes(),NAMES,OUTPUTS)
            x=load(name,'val')[0][:8].flatten(0,1).permute(0,3,1,2)[:,:6].contiguous().float()/127.5-1
            net.eval().cuda()
            h=torch.zeros(STATE,device='cuda')
            errors=[]
            for frame in x.split(1):
                expected,h=net(frame,h)
                out=trt(frame)
                errors.append((expected-out).abs().mean())
            mae=torch.stack(errors).mean().item()
            if not np.isfinite(mae) or mae>.02:raise ValueError(f'TRT drift {mae}')
            trt.reset()
            torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(10):
                for frame in x.split(1):trt(frame)
            torch.cuda.synchronize()
            fps=10*len(x)/(time.perf_counter()-start)
            print(name,'TRT GPU resident',fps,'MAE',mae,flush=True)
            report[name]=dict(fps=fps,mae=mae)
            net.cpu()
            del trt
    for name,*_ in SETS:
        (live/(name+'.candidate')).replace(live/(name+'.plan'))
        (live/(name+'.png')).write_bytes((OUT/(name+'.png')).read_bytes())
    (live/'export.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()

