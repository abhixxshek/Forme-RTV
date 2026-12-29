from pathlib import Path
import json
import re
from functools import lru_cache
import cv2
import numpy as np
import torch
from util.densepose_util import IUV2SSDP
from util.cv2_trans_util import TemporalSmoothing

_parts=np.zeros((1,256,3),np.uint8)
_parts[0,:,0]=np.arange(256,dtype=np.uint8)
_ssdp=IUV2SSDP(_parts)[0]
_tables=tuple(np.ascontiguousarray(ch) for ch in _ssdp.T)

def fast_ssdp(raw):
    parts=cv2.extractChannel(raw,0)
    result=cv2.merge([cv2.LUT(parts,table) for table in _tables])
    # Non-body pixels retain the original UV values in the training transform.
    cv2.copyTo(raw,cv2.compare(parts,0,cv2.CMP_EQ),result)
    return result

CODE = "rose_rnn"
PLAN = Path("checkpoints/author_recurrent_v1/recurrent-five-pass.l5.plan")
STUDIO = Path('../training-data/studio')
STUDENTS = Path('checkpoints/conditioned_v1/live')
PUBLIC = Path('checkpoints/public_v2/live')

@lru_cache(maxsize=128)
def published(code):
    if isinstance(code,str) and re.fullmatch('live_[a-f0-9]{32}',code):
        path=PUBLIC.parent/'best.pt'
        if path.exists() and (Path('../showroom/data')/(code[5:]+'.jpg')).is_file():
            return path,'long'
        return None
    if code in ('rtv_coat','rtv_han','rtv_dress'):
        folder=Path('../training-data/pretrained')/(code[4:]+'_seq_vmssdp2ta_576')
        name=json.loads((folder/'latest_net_G.result.json').read_text())['plan']
        if name in ('latest_net_G.l3.plan','latest_net_G.l5.plan') and (folder/name).is_file():
            return folder/name,'long'
        return None
    if code in ('student_onyx','student_ivory','student_ruffle'):
        path=PUBLIC/(code[8:]+'.plan')
        if path.is_file() and (PUBLIC/'export.json').exists():
            return path,'short' if code=='student_ruffle' else 'long'
        return None
    if code in ('student_rose','student_jersey'):
        path=STUDENTS/(code[8:]+'.plan')
        if path.is_file() and (STUDENTS/'export.json').exists():
            return path,'long' if code=='student_rose' else 'short'
        return None
    if code == CODE and PLAN.exists():
        return PLAN, "long"
    if not isinstance(code,str) or not re.fullmatch(r'g_[0-9a-f]{16}',code):
        return None
    folder = STUDIO/code
    manifest = json.loads((folder/'published.json').read_text())
    name = manifest['plan']
    if not re.fullmatch(r'latest_net_G\.l[35]\.plan',name):
        raise ValueError("Invalid studio engine")
    plan = folder/'model'/name
    if not plan.is_file():
        raise FileNotFoundError(plan)
    return plan, manifest['sleeve']

def recurrent_model(code):
    try:
        return published(code)
    except (OSError,ValueError,KeyError):
        return None


class Blouse:
    def __init__(self, processor, plan=PLAN):
        from SMPL.fullbody_smpl.FullBody import FullBodySMPL
        from benchmark_trt_recurrent import RecurrentEngine
        self.body = FullBodySMPL()
        self.body.flat_render = processor.upper_body.flat_render
        self.student = plan.parent in (STUDENTS,PUBLIC)
        self.selected=None
        if plan.suffix=='.pt':
            from upload_live import Uploaded
            self.student=True
            self.engine=Uploaded(plan)
        elif self.student:
            self.engine=RecurrentEngine(plan.read_bytes(),['input','h'],['rgba','next_h'])
        else:
            self.engine = RecurrentEngine(plan.read_bytes())
        self.plan = plan
        self.smooth = TemporalSmoothing(c=.35)
        self.last = None
        self.prev_arms = None

    def render(self, image, prepared, timestamp):
        # A hard pose jump can leave a detached recurrent sleeve after a cut.
        jump=False
        if len(prepared)>4 and self.plan.parent.name.startswith('han_seq_'):
            current=prepared[4][16:22,:2]
            if self.prev_arms is not None and np.isfinite(current).all():
                travel=np.linalg.norm(current-self.prev_arms,axis=1)
                trunk=np.linalg.norm(current[:2].mean(0)-prepared[4][0,:2])
                jump=travel[2:].max()>max(36,.52*trunk)
            self.prev_arms=current.copy()
        if self.last is None or timestamp-self.last > .4 or jump:
            self.engine.reset()
            self.smooth = TemporalSmoothing(c=.35)
        self.last = timestamp
        iuv, vm, affine = prepared[:3]
        # Measure movement in crop pixels so the response is independent of camera size.
        # During a turn, give the current pose more weight than a stale crop.
        if self.smooth.past_trans is not None and len(prepared)>4:
            arms = prepared[4][16:22,:2]
            if np.isfinite(arms).all():
                delta = affine-self.smooth.past_trans
                pixels = np.linalg.norm(arms @ delta[:,:2].T + delta[:,2],axis=1)
                self.smooth.c = float(np.interp(pixels.max(),[2,14],[.35,.06]))
        affine, _ = self.smooth(affine)
        def crop(frame):
            return cv2.warpAffine(frame, affine, (432,576), flags=cv2.INTER_NEAREST)
        if self.student:
            # SSDP is a pixelwise transform, so decimate before computing it.
            if getattr(self.engine,'adaptive',None):
                # Match the training transform with one resampling operation per map.
                raw=cv2.warpAffine(iuv,affine*(2/3),(288,384),flags=cv2.INTER_NEAREST)
                body=cv2.warpAffine(vm,affine*(2/3),(288,384),flags=cv2.INTER_NEAREST)
            else:
                raw=cv2.resize(crop(iuv),(288,384),interpolation=cv2.INTER_NEAREST)
                body=cv2.resize(crop(vm),(288,384),interpolation=cv2.INTER_NEAREST)
            pair=cv2.merge((*cv2.split(body)[::-1],*cv2.split(fast_ssdp(raw))))
            affine=affine*(2/3)
        else:
            pair=cv2.merge((*cv2.split(crop(vm))[::-1],*cv2.split(fast_ssdp(crop(iuv)))))
        x = torch.from_numpy(pair).cuda().permute(2,0,1).unsqueeze(0)
        rgba = self.engine(x.float().div_(127.5).sub_(1))[0]
        bgra = rgba[[2,1,0,3]].float().add_(1).mul_(127.5).clamp_(0,255)
        pixels = bgra.byte().permute(1,2,0).contiguous().cpu().numpy()
        if self.plan.suffix=='.pt':
            self.engine.remember(prepared[4],pixels)
        return cv2.warpAffine(pixels, affine, image.shape[1::-1],
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)

class PoseTracker:
    """Track pose maps from the latest measured pose, never from a warped result."""
    def __init__(self):
        self.anchor = None
        self.age = 0
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def prepare(self, processor, image, timestamp,on_refresh=None):
        self.mapping=None
        h, w = image.shape[:2]
        gray = cv2.cvtColor(cv2.resize(image, (w//3, h//3)), cv2.COLOR_BGR2GRAY)
        elapsed=timestamp-getattr(self,'timestamp',timestamp)
        if self.anchor is not None and self.age < 7 and 0<=elapsed<.28:
            self.quiet_only=self.age>=4 or elapsed>=.20
            quiet=gray.shape==self.gray.shape and (not self.quiet_only or cv2.norm(gray,self.gray,cv2.NORM_INF)<=32)
            result = self.track(gray, w, h) if quiet else None
            if result is not None:
                self.age += 1
                return result
        if on_refresh is not None:
            on_refresh()
        self.anchor = processor.prepare(image, with_depth=True)
        self.gray = gray
        self.timestamp = timestamp
        self.age = 0
        return self.anchor

    def track(self, gray, w, h):
        iuv, vm, affine, inverse, joints = self.anchor
        if gray.shape != self.gray.shape:
            return None
        flow = self.flow.calc(gray, self.gray, None)
        if self.quiet_only:
            # Extend a measured pose only on nearly static shots. Screen
            # movement and local photometric changes veto the extension.
            if cv2.norm(flow,cv2.NORM_INF)>1.25:
                return None
        # Suppress subpixel estimator noise on stationary fabric. Always
        # measure against the anchor so slow real motion accumulates.
        if cv2.norm(flow,cv2.NORM_INF)<.14:
            self.mapping=False
            return self.anchor
        if not cv2.checkRange(flow, minVal=-min(gray.shape)*.09, maxVal=min(gray.shape)*.09)[0]:
            return None
        if not hasattr(self, 'grid') or self.grid.shape[:2] != (h,w):
            self.grid = np.indices((h,w), dtype=np.float32)[::-1].transpose(1,2,0).copy()
        flow[:,:,0] *= w/gray.shape[1]
        flow[:,:,1] *= h/gray.shape[0]
        displacement = cv2.resize(flow, (w,h))
        mapping = self.grid + displacement
        points = joints[:,:2].copy()
        for _ in range(2):
            offset = cv2.remap(displacement, points[:,None,:], None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            points = joints[:,:2]-offset[:,0]
        if np.max(np.linalg.norm(points[16:24]-joints[16:24,:2], axis=1)) > h*.042:
            return None
        # Re-estimate depth on turns and as a wrist passes in front of the chest.
        shoulders = points[16]-points[17]
        original = joints[16,:2]-joints[17,:2]
        if np.linalg.norm(shoulders-original) > max(4, .07*np.linalg.norm(original)):
            return None
        center = points[16:18].mean(axis=0)
        crossing = np.abs(points[20:22,0]-center[0]) < .5*abs(shoulders[0])
        arm_motion = np.linalg.norm(points[18:22]-joints[18:22,:2], axis=1).max()
        side_view = abs(shoulders[0]) < .45*np.linalg.norm(center-points[0])
        # A single hand can move behind a torso even with little average motion.
        # Reject inconsistent inverse flow or a change in arm ordering, and
        # refresh depth and part visibility from a new pose measurement.
        if not np.isfinite(points).all():
            return None
        arms = points[16:22]
        mapped = cv2.remap(displacement, arms[:,None,:], None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)[:,0]
        residual = np.linalg.norm(arms+mapped-joints[16:22,:2],axis=1)
        if residual.max() > max(2,h*.005):
            return None
        old = joints[16:22,:2]
        lengths = np.linalg.norm(arms[2:]-arms[:-2],axis=1)
        previous = np.linalg.norm(old[2:]-old[:-2],axis=1)
        if np.any(abs(lengths-previous) > np.maximum(4,previous*.12)):
            return None
        if (arms[4,0]-arms[5,0])*(old[4,0]-old[5,0]) < 0:
            return None
        if (crossing.any() or side_view) and arm_motion > max(3, h*.013):
            return None
        if self.age >= 1 and (crossing.any() or side_view) and arm_motion > 2:
            return None
        updated = joints.copy()
        updated[:,:2] = points
        transform = affine.copy()
        shift = np.mean(points[[0,9,12]]-joints[[0,9,12],:2],axis=0)
        transform[:,2] -= transform[:,:2] @ shift
        def warp(data):
            return cv2.remap(data, mapping, None, cv2.INTER_NEAREST)
        self.mapping=mapping
        return warp(iuv), warp(vm), transform, cv2.invertAffineTransform(transform), updated
