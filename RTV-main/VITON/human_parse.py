"""Per-frame semantic parsing, conservative clothing replacement and arm occlusion."""
from pathlib import Path
import cv2
import numpy as np


class HumanParser:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        path = Path(__file__).resolve().parents[2] / "showroom/static/pose/selfie.tflite"
        self.model = Interpreter(model_path=str(path), num_threads=4)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]

    def __call__(self, bgr):
        small = cv2.resize(bgr, (256,256), interpolation=cv2.INTER_LINEAR)
        # Embedded TFLite metadata specifies RGB, mean and std 127.5.
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
        self.model.set_tensor(self.input, ((rgb - 127.5) / 127.5)[None])
        self.model.invoke()
        logits = self.model.get_tensor(self.output)[0]
        planes=cv2.split(logits)
        labels=np.zeros(logits.shape[:2],np.uint8)
        best=planes[0]
        for index in (1,2,3,5):
            labels[cv2.compare(planes[index],best,cv2.CMP_GT)!=0]=index
            best=cv2.max(planes[index],best)
        # Require a margin before using a clothing pixel to change the silhouette.
        margin=planes[4]-best
        labels[(margin>0)|((margin==0)&(labels==5))]=5
        labels[margin>=.45]=4
        return cv2.resize(labels, bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def front_arms(joints, parts, skin, short):
    """Compare depth along each forearm to a shoulder/hip torso plane."""
    front = np.zeros(parts.shape, np.uint8)
    if not np.isfinite(joints).all():
        return front
    left, right = joints[16:18]
    shoulder = (left + right) * .5
    hips = joints[0]
    length = np.linalg.norm(hips[:2]-shoulder[:2])
    if length < 12:
        return front
    axis = left-right
    width2 = max(float(axis[:2] @ axis[:2]), (.32*length)**2)
    for elbow, wrist, hand, arm_ids in ((18,20,22,(19,21,4)), (19,21,23,(20,22,3))):
        a,b = joints[elbow], joints[wrist]
        # DensePose supplies visible surface identity even during a turn.
        region = (parts==arm_ids[0]) | (parts==arm_ids[1]) | (parts==arm_ids[2])
        y,x = np.nonzero(region & skin)
        if not len(x):
            continue
        d = b-a
        t = np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/max(1.,d[:2]@d[:2]),0,1)
        near = (x-a[0]-t*d[0])**2+(y-a[1]-t*d[1])**2 < (.18*length)**2
        hand_zone = (x-joints[hand,0])**2+(y-joints[hand,1])**2 < (.19*length)**2
        along = np.clip((y-shoulder[1])/max(1.,hips[1]-shoulder[1]),0,1)
        across = np.clip(((x-shoulder[0])*axis[0]+(y-shoulder[1])*axis[1])/width2,-.5,.5)
        torso_z = shoulder[2]+along*(hips[2]-shoulder[2])+across*axis[2]
        z = np.where(hand_zone, joints[hand,2], a[2]+t*d[2])
        keep = (near | hand_zone) & (z < torso_z-.035)
        if not short:
            # Keep generated long sleeves up to the wrist. Only reveal
            # the palm side of that joint when the hand comes forward.
            palm = joints[hand,:2]-b[:2]
            keep &= hand_zone & ((x-b[0])*palm[0]+(y-b[1])*palm[1] > 0)
        front[y[keep],x[keep]] = 255
    return front


def align_cuffs(layer, parts, joints):
    """Correct lateral drift only on isolated, well-localized long sleeves."""
    if not np.isfinite(joints).all():
        return
    h,w = parts.shape
    for elbow, wrist, ids in ((18,20,(19,21)),(19,21,(20,22))):
        a,b = joints[elbow,:2], joints[wrist,:2]
        d = b-a
        length = np.linalg.norm(d)
        if length < 30:
            continue
        radius = int(min(48, length*.5))
        center = a+.78*d
        x,y = np.rint(center).astype(int)
        if x<radius or y<radius or x+radius>=w or y+radius>=h:
            continue
        roi = np.s_[y-radius:y+radius, x-radius:x+radius]
        p = parts[roi]
        tile = layer[roi]
        forearm = (p==ids[0]) | (p==ids[1])
        if np.count_nonzero(forearm) < radius:
            continue
        # Avoid shifting chest pixels or the opposite sleeve during a crossing.
        if np.any((p>0) & (p<3)) or np.any((p>=19) & (p<=22) & ~forearm):
            continue
        normal = np.array([-d[1],d[0]],np.float32)/length
        yy,xx = np.mgrid[-radius:radius,-radius:radius].astype(np.float32)
        band = np.abs(xx*d[0]+yy*d[1]) < length*radius*.25
        across = xx*normal[0]+yy*normal[1]
        arm = across[band & forearm]
        sleeve = across[band & (tile[:,:,3]>160)]
        if min(len(arm),len(sleeve))<radius or max(abs(sleeve.min()),abs(sleeve.max()))>.9*radius:
            continue
        error = float(arm.mean()-sleeve.mean())
        if not 1.5 < abs(error) < radius*.4:
            continue
        # Smoothly taper toward the elbow and tile boundary.
        weight = np.clip((1-(xx*xx+yy*yy)/radius**2)*1.6,0,1)
        offset = weight*np.clip(error*.8,-5.,5.)
        tile[:] = cv2.remap(tile, xx+radius-offset*normal[0], yy+radius-offset*normal[1],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def separate_sleeves(cloth, part, joints, labels, short):
    """Use visible arm parts and joint depth to shade cloth at a crossing."""
    if not np.isfinite(joints).all():
        return
    shoulder = joints[16:18].mean(axis=0)
    hip = joints[0]
    scale = np.linalg.norm(shoulder[:2]-hip[:2])
    if scale < 25:
        return
    radius = int(np.clip(scale*.13, 4, 38))
    coverage = np.zeros(part.shape, np.uint8)
    for side in range(2):
        for start in ([16] if short else [16,18]):
            a, b = joints[start+side], joints[start+2+side]
            ids = 15 + side + (4 if start == 18 else 0)
            visible = (part == ids) | (part == ids+2)
            y,x = np.nonzero(visible)
            if len(x) < radius:
                continue
            direction = b-a
            t = np.clip(((x-a[0])*direction[0]+(y-a[1])*direction[1]) /
                        max(1., direction[:2]@direction[:2]), 0, 1)
            near = (x-a[0]-t*direction[0])**2+(y-a[1]-t*direction[1])**2 < (radius*1.7)**2
            along = np.clip((y-shoulder[1])/max(1.,hip[1]-shoulder[1]),0,1)
            depth = shoulder[2]+along*(hip[2]-shoulder[2])
            # At the shoulder the sleeve is sewn to the torso. Shade only
            # detached foreground segments which actually cross the chest.
            z=depth-(a[2]+t*direction[2])
            gain=np.clip((z+.005)/.045,0,1)
            if start==16:
                gain*=np.clip((t-.38)/.42,0,1)
                axis=joints[16,:2]-joints[17,:2]
                width2=max(float(axis@axis),(.32*scale)**2)
                lateral=np.abs((x-shoulder[0])*axis[0]+(y-shoulder[1])*axis[1])/width2
                gain*=np.clip((.49-lateral)/.18,0,1)
            coverage[y[near],x[near]]=(255*gain[near]).astype(np.uint8)
    x,y,w,h=cv2.boundingRect(coverage)
    if not w:return
    # Keep the complete Gaussian support, including the antialiased rim.
    margin=int(np.ceil(4*max(1.5,radius*.43)))+3
    patch=np.s_[max(0,y-margin):y+h+margin,max(0,x-margin):x+w+margin]
    coverage=coverage[patch]
    part,cloth,labels=part[patch],cloth[patch],labels[patch]
    # Apply a soft contact shadow on the torso side only. Preserve garment RGB detail.
    sleeve = cv2.GaussianBlur(coverage,(5,5),1).astype(np.float32)/255
    shadow = cv2.GaussianBlur(sleeve,(0,0),max(1.5,radius*.43))
    torso = ((part==1)|(part==2)) & (cloth[:,:,3]>140) & (labels!=2)
    weight = np.clip(shadow-sleeve,0,.5)*.58
    colors = cloth[:,:,:3]
    # Preserve gradients inside each sleeve and emphasize the near edge.
    rim = np.clip(sleeve-shadow,0,.5)*.12
    factor = np.where(torso, 1-weight, 1+rim)
    colors[:] = cv2.multiply(colors, cv2.merge([factor]*3), dtype=cv2.CV_8U)


def replace_clothing(layer, iuv, joints, labels, code, fitted_long=False):
    # Labels: background, hair, skin, face, clothing, other.
    if code.startswith("jin_") or code == "rose_rnn":
        align_cuffs(layer, iuv[:,:,0], joints)
    alpha = layer[:,:,3]
    x,y,w,h = cv2.boundingRect(alpha)
    if not w:
        return layer
    radius = int(np.clip(round(h*.026), 2, 9))
    roi = np.s_[max(0,y-radius):y+h+radius, max(0,x-radius):x+w+radius]
    cloth = layer[roi]
    alpha = cloth[:,:,3]
    part = iuv[roi][:,:,0]
    label = labels[roi]
    local = joints.copy()
    local[:,:2] -= [max(0,x-radius),max(0,y-radius)]
    short = code.startswith("lab_")
    front = front_arms(local, part, label==2, short)
    protected = (label==1) | (label==3) | (part==3) | (part==4) | (part>=23)
    # Recover visible palms when DensePose assigns a crossed hand to the chest.
    if np.isfinite(local).all():
        for wrist, palm in ((20,22),(21,23)):
            center = local[palm,:2]
            reach = np.linalg.norm(center-local[wrist,:2])
            if reach < 3 or local[palm,2] >= local[16:18,2].mean():
                continue
            zone = np.zeros(part.shape,np.uint8)
            cv2.circle(zone,tuple(np.rint(center).astype(int)),int(min(reach*1.55,h*.12)),1,-1)
            protected |= (zone!=0) & (label==2)
    # Only replace source fabric immediately outside the generated surface.
    # Exclude legs, background, skin and the intentional opening of a blazer.
    surface = (part==1) | (part==2) | ((part>=15) & (part<=(18 if short else 22)))
    candidate = (label==4) & surface & (alpha<128) & ~protected
    if not short:
        # Recover missing fabric along the inner sleeve where the model
        # predicts background. Require both the parser and body surface.
        sleeve = (part>=15) & (part<=22)
        if fitted_long and np.isfinite(local).all():
            # Fill only measured skin inside a fitted sleeve, stopping before the wrist.
            y0,x0=np.nonzero(sleeve & (label==2) & (alpha<128) & ~protected)
            if len(x0):
                arm_index=(part[y0,x0]%2==0).astype(np.int32)
                elbow=local[18+arm_index,:2]
                axis=local[20+arm_index,:2]-elbow
                offset=np.column_stack((x0,y0))-elbow
                length2=(axis*axis).sum(1)
                t=(offset*axis).sum(1)/np.maximum(1,length2)
                inside=(part[y0,x0]<=18)|((length2>144)&(t<.88)&(t>-.2))
                candidate[y0[inside],x0[inside]]=True
        radius_map = np.where(sleeve, min(12, radius*2), radius)
        # DensePose can miss a thin strip between an arm and torso. Restrict
        # repair there to enclosed clothing pixels close to measured parts.
        gap = cv2.morphologyEx(surface.astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((5,5),np.uint8))
        candidate |= (gap!=0) & (part==0) & (label==4) & (alpha<128) & ~protected
    else:
        radius_map = radius
    if code=="jin_22":
        # Preserve gaps between the two lapels along each scanline.
        inside = alpha>127
        candidate &= ~(np.maximum.accumulate(inside,axis=1) &
                       np.maximum.accumulate(inside[:,::-1],axis=1)[:,::-1])
    if candidate.any():
        core = (alpha>180) & ~protected
        if core.any():
            dist, ids = cv2.distanceTransformWithLabels(
                (~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            fill = candidate & (dist <= radius_map)
            # A nearby torso texel is a bad source for a missing sleeve, and
            # vice versa. Retry rejected pixels on their own visible surface.
            regions = np.zeros_like(part,dtype=np.uint8)
            regions[(part==1)|(part==2)] = 1
            arm = (part>=15)&(part<=22)
            regions[arm] = 2+(part[arm]%2)
            owners = np.zeros(int(ids.max())+1,np.uint8)
            owners[ids[core]] = regions[core]
            mismatch = fill & (regions!=0) & (regions!=owners[ids])
            if mismatch.any():
                fill[mismatch] = False
                for region in (1,2,3):
                    holes = mismatch & (regions==region)
                    donors = core & (regions==region)
                    if not holes.any() or not donors.any():
                        continue
                    d, idx = cv2.distanceTransformWithLabels(
                        (~donors).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
                    valid = holes & (d<=radius_map)
                    lookup = np.zeros(int(idx.max())+1,ids.dtype)
                    lookup[idx[donors]] = ids[donors]
                    ids[valid] = lookup[idx[valid]]
                    dist[valid] = d[valid]
                    fill |= valid
            if fill.any():
                # Copy only nearby synthesized fabric. Never generate exposed skin.
                palette = np.empty((int(ids.max())+1,3), np.uint8)
                palette[ids[core]] = cloth[core,:3]
                cloth[fill,:3] = palette[ids[fill]]
                alpha[fill] = np.clip((radius_map+.5-dist)[fill]*255,0,255).astype(np.uint8)
    separate_sleeves(cloth, part, local, label, short)
    alpha[protected] = 0
    if front.any():
        coverage = cv2.GaussianBlur(front,(3,3),.7)
        np.minimum(alpha,255-coverage,out=alpha)
    return layer
