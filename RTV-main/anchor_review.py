"""Visual check for held-out garments. Predictions are shown without mirror styling."""
from train_anchor import out,batches,tensors,rollout,Anchored,torch,cv2,np
import json

@torch.inference_mode()
def review():
    ck=torch.load(out/'candidate.pt',weights_only=True,map_location='cpu')
    net=Anchored().eval()
    net.load_state_dict(ck['model'])
    net.cuda()
    data=batches()
    rows=[]
    influence=[]
    def masked(rgb,a):
        img=(rgb+1)*127.5*a+185*(1-a)
        return img.byte().permute(1,2,0).cpu().numpy()[:260,34:254,::-1].copy()
    for index,row in enumerate(data['test']):
        refs,tone,x,_=tensors([row])
        y=rollout(net,refs,tone,x)
        direct=rollout(net,refs,tone,x,False)
        mask=x[:,2:,9:]
        change=((y[:,2:,:3]-direct[:,2:,:3]).abs()*mask).sum()/(3*mask.sum()+1)
        influence.append(float(change)*127.5)
        if index%10 not in (2,6):continue
        ref=((refs[0]+1)*127.5).byte().permute(1,2,0).cpu().numpy()
        a=masked(x[0,-1,6:9]*2-1,x[0,-1,9:])
        b=masked(y[0,-1,:3],y[0,-1,3:].sigmoid())
        rows.append(np.hstack([cv2.resize(ref[:,:,::-1],(220,260)),a,b]))
    head=np.full((32,660,3),24,np.uint8)
    for i,title in enumerate(('Product','Video mask','Neural prediction')):
        cv2.putText(head,title,(220*i+10,23),cv2.FONT_HERSHEY_SIMPLEX,.63,(235,235,235),1,cv2.LINE_AA)
    cv2.imwrite(str(out/'holdout.jpg'),np.vstack([head,*rows]))
    print('Anchor mean RGB change in subsequent visible fabric (0-255):',np.mean(influence))
if __name__=='__main__':review()

