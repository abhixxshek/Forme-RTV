"""CPU regression tests for pose maps, forearm protection and shoulder repair."""
import numpy as np
from student_detail import guard_sleeves
from native_blouse import fast_ssdp,IUV2SSDP

def check():
    raw=np.random.default_rng(9).integers(0,256,(384,288,3),dtype=np.uint8)
    raw[:,:,0]%=25
    assert np.array_equal(fast_ssdp(raw),IUV2SSDP(raw))
    image=np.zeros((160,160,4),np.uint8)
    image[25:125,20:140]=[160,170,180,255]
    image[25:125,20:75,0]=110
    image[34:40,35:40]=0
    image[70:105,55:105]=0
    parts=np.ones((160,160,3),np.uint8)
    parts[34:40,35:40,0]=15
    parts[60:72,25:51,0]=19
    labels=np.full((160,160),4,np.uint8)
    labels[60:72,25:51]=2
    joints=np.zeros((24,3),np.float32)
    joints[16,:2]=50,25
    joints[17,:2]=110,25
    joints[0,:2]=80,125
    guard_sleeves(image,parts,labels,True,joints,tint_blue=False)
    assert image[37,37,3]>180 and image[37,37,0]==110
    assert image[66,32,3]==0 and image[88,80,3]==0
    assert image[50,100].tolist()==[160,170,180,255]
    print('PASS pose parity, shoulder repair, forearm occlusion, large-gap and color protection')
if __name__=='__main__':check()

