"""CPU checks for garment conditioning and anchor selection, without a webcam."""
import unittest
from types import SimpleNamespace
from anchored import Anchored,STATE,torch,np,product,blended_mask
from upload_live import Uploaded
from live_fabric import motion_risk,arm_memory,solid_interior,support_cloth,visible_top

class AnchorTests(unittest.TestCase):
    def test_reject_hip_patch(self):
        joints=np.zeros((24,3),np.float32)
        joints[0,:2]=[60,100]
        joints[16:18,:2]=[[70,20],[50,20]]
        alpha=np.zeros((120,120),np.uint8)
        alpha[89:100,45:68]=255
        self.assertFalse(visible_top(alpha,joints))
        alpha[30:90,45:68]=255
        self.assertTrue(visible_top(alpha,joints))

    def test_support_requires_current_clothing(self):
        joints=np.zeros((24,3),np.float32)
        joints[0,:2]=[60,100]
        joints[16:18,:2]=[[90,20],[30,20]]
        labels=np.full((120,120),4,np.uint8)
        parts=np.ones_like(labels)
        layer=np.zeros((120,120,4),np.uint8)
        layer[45:60,40:50]=[30,40,50,255]
        parts[50,55:59]=[3,4,19,23]
        labels[50,60:63]=[0,2,3]
        support_cloth(layer,parts,labels,joints,True)
        self.assertEqual(layer[50,53,3],230)
        self.assertTrue((layer[50,55:59,3]==0).all())
        self.assertTrue((layer[50,60:63,3]==0).all())
        self.assertEqual(layer[115,60,3],0)

    def test_opaque_core_and_protected_gaps(self):
        layer=np.zeros((3,5,4),np.uint8)
        layer[:,:,3]=[0,54,128,212,255]
        solid_interior(layer[:,:,3])
        self.assertEqual(layer[0,0,3],0)
        self.assertEqual(layer[0,1,3],54)
        self.assertTrue((layer[:,3:,3]==255).all())

    def test_arm_history_changes_locally(self):
        x=torch.zeros(1,6,384,288)
        initial,_=arm_memory(x,None)
        x[:,3,0:8,0:8]=1
        x[:,5,0:8,0:8]=-1
        current,gate=arm_memory(x,initial)
        self.assertLess(float(gate[0,0,0,0]),.3)
        self.assertEqual(float(gate[0,0,-1,-1]),1.)
        self.assertTrue((arm_memory(x,current)[1]==1).all())

    def test_turn_and_cross(self):
        joints=np.zeros((24,3),np.float32)
        joints[0,:2]=[100,140]
        joints[16:22,:2]=[[145,20],[55,20],[160,70],[40,70],[170,130],[30,130]]
        self.assertEqual(motion_risk(joints,None),(False,False,False))
        prev=joints[16:22,:2].copy()
        joints[20:22,0]=[40,160]
        self.assertEqual(motion_risk(joints,prev),(True,False,True))
        joints[16:18,0]=[110,90]
        self.assertTrue(motion_risk(joints,None)[1])

    def test_sleeve_support_stops_at_hand(self):
        pose=torch.zeros(1,6,1,4)
        pose[0,3:6,0]=torch.tensor([[1,1,-1,1],[-1,1,1,1],[-1,1,-1,1]])
        a=torch.zeros(1,1,1,4)
        prior=torch.ones_like(a)
        self.assertTrue(torch.allclose(blended_mask(a,prior,pose,False).flatten(),
                                       torch.tensor([.94,.5,.5,.5])))
        self.assertTrue((blended_mask(a,prior,pose,True)==.5).all())

    def test_color_and_gradient(self):
        ref,tone=product(np.full((130,90,3),[20,100,230],np.uint8))
        self.assertTrue(torch.allclose(tone.flatten(),torch.tensor([230.,100.,20.])/127.5-1))
        model=Anchored().eval()
        cond=model.encode(ref[None])
        h=torch.zeros(STATE)
        pose=torch.zeros(1,6,384,288)
        first,h=model.step(pose,h,h,cond,tone[None])
        view=model.capture(first)
        self.assertEqual(view.shape,cond.shape)
        self.assertIsNone(torch.autograd.grad(view.sum(),first,allow_unused=True)[0])
        y,_=model.step(pose,h,view,cond,tone[None])
        y.mean().backward()
        self.assertGreater(model.snapshot[-1].weight.grad.abs().sum().item(),0)

    def test_crossing_and_reset(self):
        upload=Uploaded.__new__(Uploaded)
        bufs={k:torch.ones(STATE) for k in ('h','anchor','snapshot','cond')}
        upload.adaptive=SimpleNamespace(buffers=bufs)
        upload.reset()
        joints=np.zeros((24,3),np.float32)
        joints[[16,17,0],:2]=[[150,0],[50,0],[100,120]]
        pixels=np.zeros((384,288,4),np.uint8)
        pixels[50:150,60:160,3]=255
        joints[20:22,0]=100
        for _ in range(3):upload.remember(joints,pixels)
        self.assertFalse(upload.locked)
        joints[20:22,0]=[190,10]
        upload.remember(joints,pixels)
        self.assertTrue(upload.locked)
        bufs['snapshot'].fill_(2)
        upload.remember(joints,pixels)
        self.assertTrue((bufs['anchor']==1).all())
        upload.reset()
        self.assertFalse(upload.locked)
        self.assertTrue((bufs['anchor']==0).all())
        self.assertTrue((bufs['cond']==1).all())

if __name__=='__main__':
    torch.set_num_threads(3)
    unittest.main()
