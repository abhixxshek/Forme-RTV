"""Create aligned four-frame supervised clips from the public pairs."""
from pathlib import Path
import sys,os,json
base=Path(__file__).resolve().parents[2]
data=base/'training-data/expand'
sys.path.insert(0,str(base/'.rtv/photo-libs'))
from fashn_human_parser import FashnHumanParser
from native_mirror import initialize,rtv,glfw,cv2,np,torch
from native_blouse import fast_ssdp
from SMPL.fullbody_smpl.FullBody import FullBodySMPL
os.environ['RTV_FPN_TRT']='16'
hold={'00011','1009776','00007'}
choices='00005 00013 00014 00017 00018 1000960 1000968 1001003 1001005 1001006 1008278 00011 1009776 00007'.split()

@torch.inference_mode()
def prepare():
    display,pipe=initialize(384,512,True,False)
    proc=pipe.processor
    proc.full_body=FullBodySMPL()
    proc.full_body.flat_render=proc.upper_body.flat_render
    proc.smpl_regressor.regressor_model.fix_body=True
    glfw.make_context_current(proc.upper_body.flat_render.opengl_context)
    parser=FashnHumanParser(str(base/'.rtv/weights/parser'),device='cuda')
    for name in choices:
        folder=data/name
        if (folder/'clips.json').exists():continue
        cap=cv2.VideoCapture(str(folder/'raw.mp4'))
        count=int(cap.get(7))
        starts=np.linspace(int(count*.09),int(count*.91)-4,10,dtype=int)
        good=[]
        for start in starts:
            cap.set(1,int(start))
            frames=[]
            for j in range(4):
                ok,im=cap.read()
                if not ok:break
                im=cv2.resize(im,(384,512),interpolation=cv2.INTER_AREA)
                pose=proc.prepare(im,with_depth=True)
                if pose is None:break
                raw,vm,aff,_,joints=pose
                aff=aff*(2/3)
                rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
                a=(parser.predict(rgb)==3).astype(np.uint8)*255
                def crop(x,mode=cv2.INTER_NEAREST):
                    return cv2.warpAffine(x,aff,(288,384),flags=mode)
                mask=crop(a)
                x,y,w,h=cv2.boundingRect(mask)
                if not 1800<cv2.countNonZero(mask)<36000 or y<3 or y+h>281 or w<35:break
                if j and np.count_nonzero(mask&frames[-1][:,:,9])<.55*np.count_nonzero(mask|frames[-1][:,:,9]):break
                if not j:
                    first=im.copy()
                    transform=aff.copy()
                frames.append(np.dstack((crop(vm)[:,:,::-1],fast_ssdp(crop(raw)),crop(rgb,cv2.INTER_LINEAR),mask)))
            if len(frames)==4:
                key=str(start)
                np.save(folder/(key+'.npy'),np.stack(frames))
                np.save(folder/(key+'-aff.npy'),transform)
                cv2.imwrite(str(folder/(key+'.jpg')),first)
                good.append(key)
        cap.release()
        (folder/'clips.json').write_text(json.dumps(dict(starts=good,split='test' if name in hold else 'train')))
        print(name,len(good),flush=True)
    proc.pose_pool.shutdown()
if __name__=='__main__': prepare()

