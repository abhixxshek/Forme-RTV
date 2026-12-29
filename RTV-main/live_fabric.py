"""Motion and coverage helpers for the live image-conditioned top."""
import cv2
import numpy as np
import torch


def motion_risk(joints, previous):
    if joints is None or not np.isfinite(joints).all():
        return False,False,False
    arms=joints[16:22,:2]
    center=arms[:2].mean(0)
    height=max(1.,float(np.linalg.norm(joints[0,:2]-center)))
    width=abs(arms[0,0]-arms[1,0])
    side=width < .48*height
    # A forearm can span the chest even after the wrist has passed the far shoulder.
    left,right=center[0]-.40*width,center[0]+.40*width
    elbow,wrist=arms[2:4],arms[4:6]
    cross=bool(np.any((np.minimum(elbow[:,0],wrist[:,0])<right)&
                      (np.maximum(elbow[:,0],wrist[:,0])>left)&
                      (np.maximum(elbow[:,1],wrist[:,1])>center[1])&
                      (np.minimum(elbow[:,1],wrist[:,1])<center[1]+height)))
    fast=False
    if previous is not None:
        relative=arms-previous
        relative-=relative[:2].mean(0)
        fast=bool(np.linalg.norm(relative,axis=1).max()>.075*height)
    return cross,bool(side),fast


def arm_memory(pose,previous):
    # Red and blue differ on the two arms in SSDP. Pool to the recurrent
    # resolution and decay only the cells where visible arm ownership changed.
    ids=pose[:,3:4,3::8,3::8]-pose[:,5:6,3::8,3::8]
    if previous is None:return ids,None
    changed=torch.nn.functional.max_pool2d((ids-previous).abs(),3,1,1)
    return ids,1-.8*(changed*.5).clamp(0,1)


_fabric_lut=np.interp(np.arange(256),[0,80,150,208,255],[0,80,177,255,255]).astype(np.uint8)


def solid_interior(alpha):
    # Matte refinement already antialiases the contour. Keep the soft outside
    # edge and remove translucency inside it before hand/face occlusion.
    alpha[:]=cv2.LUT(alpha,_fabric_lut)


def visible_top(alpha,joints):
    """Require visible fabric between the shoulders and hips, not a stray cuff."""
    if not np.isfinite(joints).all():return False
    shoulder=joints[16:18,:2].mean(0)
    axis=joints[0,:2]-shoulder
    height=float(np.linalg.norm(axis))
    if height<25:return False
    mid=shoulder+.43*axis
    x,y=np.maximum(0,np.floor(mid-.28*height).astype(int))
    r,b=np.minimum(alpha.shape[::-1],np.ceil(mid+.28*height).astype(int))
    if x>=r or y>=b:return False
    return cv2.countNonZero(cv2.compare(alpha[y:b,x:r],165,cv2.CMP_GT))>.045*height**2


def support_cloth(layer,parts,labels,joints,short):
    """Recover visible top coverage from current-frame evidence, never a past overlay."""
    if not np.isfinite(joints).all():return
    shoulder=joints[16:18,:2].mean(0)
    axis=joints[0,:2]-shoulder
    height=float(np.linalg.norm(axis))
    if height<32 or axis[1]<.45*height:return
    # Restrict search to the upper body, including raised sleeves.
    points=joints[[0,16,17,18,19,20,21],:2]
    x,y=np.maximum(0,np.floor(points.min(0)-height*.52).astype(int))
    r,b=np.minimum(layer.shape[1::-1],np.ceil(points.max(0)+height*.32).astype(int))
    if r<=x or b<=y:return
    p=parts[y:b,x:r]
    shown=layer[y:b,x:r]
    alpha=shown[:,:,3]
    cloth=(labels[y:b,x:r]==4)
    if not cloth.any() or cv2.countNonZero(alpha)<64:return
    sy,sx=np.ogrid[y:b,x:r]
    dx=sx.astype(np.float32)-shoulder[0]
    dy=sy.astype(np.float32)-shoulder[1]
    along=(dx*axis[0]+dy*axis[1])/(height*height)
    across=np.abs(dx*axis[1]-dy*axis[0])/(height*height)
    torso=((p==1)|(p==2))&(along>.015)&(along<1.04)
    arm=(p>=15)&(p<=(18 if short else 22))
    # A loose top can extend a little outside the measured body surface.
    surface=(torso|arm).astype(np.uint8)
    radius=int(np.clip(round(height*.085),3,14))
    near=cv2.dilate(surface,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    gap=(p==0)&(near>0)&(across<.64)&(along>.04)&(along<1.02)
    fill=cloth&(torso|arm|gap)&(alpha<180)
    if not fill.any():return
    # Use current neural RGB, even if the silhouette head is underconfident.
    # Suppress extreme extrapolated colors at the limits of the learned crop.
    donors=(alpha>158)&cloth
    if not donors.any():donors=alpha>48
    if not donors.any():return
    colors=shown[:,:,:3]
    base=np.array(cv2.mean(colors,mask=donors.astype(np.uint8))[:3],np.float32)
    colors[fill]=np.clip(colors[fill],np.maximum(0,base-38),np.minimum(255,base+38))
    alpha[fill]=230
