"""Calibrated front-view texture residual for the two recorded products."""
from functools import lru_cache
import cv2
import numpy as np

def fabric_shading(layer,image,parts,labels):
    """Borrow only low-contrast fold shadows on confidently visible fabric."""
    x,y,w,h=cv2.boundingRect(layer[:,:,3])
    if not w:return
    roi=np.s_[y:y+h,x:x+w]
    cloth=layer[roi]
    p=parts[roi]
    gray=cv2.cvtColor(image[roi],cv2.COLOR_BGR2GRAY)
    valid=((labels[roi]==4)&(cloth[:,:,3]>220)&((p==1)|(p==2)|((p>=15)&(p<=22))))
    weight=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8))
    small=cv2.blur(gray,(5,5)).astype(np.float32)
    band=small-cv2.blur(gray,(17,17))
    # Suppress edges of old prints, hands and seams instead of copying them.
    fine=gray.astype(np.float32)-small
    delta=(band*np.maximum(0,1-np.abs(band)/24)+.55*fine*np.maximum(0,1-np.abs(fine)/14))*weight
    cloth[:,:,:3]=np.clip(cloth[:,:,:3]+delta[:,:,None],0,255)

def guard_sleeves(layer,iuv,labels,short,joints,tint_blue=True):
    """Reject isolated neural spill on background and bare forearms."""
    part=iuv[:,:,0]
    alpha=layer[:,:,3]
    x,y,w,h=cv2.boundingRect(alpha)
    if not w:return
    roi=np.s_[y:y+h,x:x+w]
    a=alpha[roi]
    surface=part[roi]
    person=labels[roi]
    skin=(person==2)
    # Require both parser and visible-part agreement to expose skin.
    cut=(surface==0)&(person==0)
    cut |= ((surface==3)|(surface==4))&skin
    if short:
        cut |= (surface>=19)&(surface<=22)&skin
    if short and tint_blue:
        # Keep the pale blue identity when a pose resembles the rose take.
        color=layer[roi][:,:,:3]
        gray=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
        tint=cv2.merge([cv2.add(gray,29),cv2.add(gray,4),cv2.subtract(gray,19)])
        color[:]=cv2.addWeighted(color,.25,tint,.75,0)
    if np.isfinite(joints).all():
        # Fill visible shirt undercoverage only between shoulders and hips.
        center=joints[16:18,:2].mean(0)
        axis=joints[0,:2]-center
        if axis@axis>625:
            yy,xx=np.ogrid[y:y+h,x:x+w]
            along=((yy-center[1])*axis[1]+(xx-center[0])*axis[0])/(axis@axis)
            torso=((surface==1)|(surface==2))&(person==4)&(along>.04)&(along<.97)
            junction=((surface>=15)&(surface<=18))&(person==4)&(along>-.08)&(along<.32)
            missed=(torso|junction)&(a<175)
            if missed.any():
                colors=layer[roi][:,:,:3]
                donors=(torso|junction)&(a>220)
                if donors.any():
                    dist,idx=cv2.distanceTransformWithLabels((~donors).astype(np.uint8),
                        cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
                    radius=np.clip(np.sqrt(axis@axis)*.055,3,13)
                    fill=missed&(dist<=radius)
                    palette=np.empty((int(idx.max())+1,3),np.uint8)
                    palette[idx[donors]]=colors[donors]
                    colors[fill]=palette[idx[fill]]
                    a[fill]=np.maximum(a[fill],np.clip(235*(radius+1-dist[fill])/2,0,235).astype(np.uint8))
    a[cv2.erode(cut.astype(np.uint8),np.ones((3,3),np.uint8))!=0]=0
    # The downsampled decoder can leave small disconnected hem islands.
    count,groups,stats,_=cv2.connectedComponentsWithStats((a>127).astype(np.uint8))
    if count>2:
        tiny=stats[:,cv2.CC_STAT_AREA]<max(8,stats[1:,cv2.CC_STAT_AREA].max()*.02)
        tiny[0]=False
        a[tiny[groups]]=0

@lru_cache(maxsize=2)
def texture(path):
    # Normalized by the visible torso in each product reference. Exclude
    # sleeves, neck, trousers and background. Do not paste an opaque rectangle.
    garment=cv2.imread(str(path.with_suffix('.png')))
    if garment is None:raise FileNotFoundError(path)
    gray=cv2.cvtColor(garment,cv2.COLOR_BGR2GRAY).astype(np.float32)
    jersey=path.stem=='jersey'
    patch=gray[43:133,62:153] if jersey else gray[33:152,53:145]
    detail=patch-cv2.GaussianBlur(patch,(0,0),6 if jersey else 3)
    h,w=patch.shape
    yy,xx=np.mgrid[:h,:w]
    feather=np.clip(np.minimum.reduce([yy,xx,w-1-xx,h-1-yy])/16.,0,1)
    if jersey:
        # The native display flips the completed frame. Keep lettering readable.
        detail=detail[:,::-1]
    return (detail*feather*(1.05 if jersey else .83)).astype(np.float32)

def add_detail(layer,iuv,joints,plan):
    if not np.isfinite(joints).all():return
    left,right=joints[16:18,:2]
    center=(left+right)*.5
    down=joints[0,:2]-center
    across=left-right
    length=np.linalg.norm(down)
    if length<25:return
    frontal=(across[0]*down[1]-across[1]*down[0])/(length*length)
    strength=float(np.clip((frontal-.23)/.28,0,1))
    if not strength:return
    tex=texture(plan)
    h,w=tex.shape
    dst=np.float32([center-.49*across+.08*down,center+.49*across+.08*down,
                    center-.49*across+.91*down])
    corners=np.vstack([dst,dst[1]+dst[2]-dst[0]])
    x,y=np.maximum(0,np.floor(corners.min(0)).astype(int))
    x1,y1=np.minimum(layer.shape[1::-1],np.ceil(corners.max(0)).astype(int))
    if x1<=x or y1<=y:return
    matrix=cv2.getAffineTransform(np.float32([[0,0],[w,0],[0,h]]),np.float32(dst-[x,y]))
    detail=cv2.warpAffine(tex,matrix,(int(x1-x),int(y1-y)))
    part=iuv[y:y1,x:x1,0]
    cloth=layer[y:y1,x:x1]
    valid=(((part==1)|(part==2))&(cloth[:,:,3]>190)).astype(np.float32)
    visibility=cv2.GaussianBlur(cv2.erode(valid,np.ones((3,3),np.uint8)),(5,5),1)*valid
    cloth[:,:,:3]=np.clip(cloth[:,:,:3]+(strength*visibility*detail)[:,:,None],0,255)

