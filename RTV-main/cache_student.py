"""Deterministic clip splits. No frames from validation can enter training."""
from student_data import *
import concurrent.futures

def read(args):
    k,i=args
    name,seq,cut,ref,t=SETS[k]
    with sample(seq,i) as z:
        assert int(z['frame'])==i
        a=mask(z,True) if k else (z['alpha']>127).astype(np.uint8)
        x,y,w,h=cv2.boundingRect(a)
        if not 9000<a.sum()<79000 or h>247 or y+h>374 or y<15 or w<70:
            return None
        if k:
            # Reject bottom leakage and fragmented cutouts from the older mask run.
            if a[336:].sum()>600 or a.sum()<.51*(z['alpha']>127).sum():return None
            if a.sum()<.61*cv2.contourArea(cv2.convexHull(cv2.findNonZero(a))):return None
        vm,dp,rgb=[cv2.resize(z[key],SIZE,interpolation=cv2.INTER_NEAREST if key!='rgb' else cv2.INTER_AREA) for key in ('vm','dp','rgb')]
        return np.dstack((vm,dp,rgb,cv2.resize(a*255,SIZE,interpolation=cv2.INTER_AREA)))

def cache():
    cv2.setNumThreads(1)
    for k,(name,seq,cut,ref,t) in enumerate(SETS):
        kept=set(json.loads((seq/'dataset_info.json').read_text())['retained'])
        for phase in ['train','val']:
            starts=[i for i in sorted(kept) if i%4==0 and set(range(i,i+4))<=kept and
                (i+3<cut if phase=='train' else i>=cut+8)]
            if phase=='train':
                starts=starts[::2 if k else 3]+[t]
            else:starts=starts[::2]
            indices=[]
            tmp=OUT/f'{name}-{phase}.bin'
            with tmp.open('wb') as f, concurrent.futures.ThreadPoolExecutor(4) as pool:
                for i in starts:
                    rows=list(pool.map(read,[(k,j) for j in range(i,i+4)]))
                    if any(row is None for row in rows):continue
                    np.stack(rows).tofile(f)
                    indices.append(i)
            print(name,phase,len(indices),'teacher',t in indices,flush=True)
            if not indices or (phase=='train' and t not in indices):raise ValueError('Inspect masks and split')
            tmp.with_suffix('.json').write_text(json.dumps(indices))
if __name__=='__main__':cache()
