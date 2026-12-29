"""Verify every candidate PNG and build a review queue, never auto-publish."""
import sys,tarfile,json
from pathlib import Path
sys.path.insert(0,str(Path('.rtv/packages').resolve()))
import cv2,numpy as np
root=Path('training-data')
items=json.loads((root/'public-index.json').read_text())
for row in items:
    folder=Path(row['video']).parent
    n,fps,shape=row['streams'][0]
    assert all(v==[n,fps,shape] for v in row['streams'])
    flagged=set(json.loads((folder/'review.json').read_text())['flagged'])
    previous=None
    with tarfile.open(folder/'candidate.tar') as tar:
        assert len(tar.getmembers())==n
        for i,member in enumerate(tar):
            assert member.name==f'{i:05d}.png'
            rgba=cv2.imdecode(np.frombuffer(tar.extractfile(member).read(),np.uint8),-1)
            assert list(rgba.shape)==shape+[4]
            mask=rgba[:,:,3]>127
            if previous is not None and (mask&previous).sum()<.6*(mask|previous).sum():
                flagged.add(i)
            previous=mask
    safe=[i for i in range(0,n-3,4) if not set(range(i,i+4))&flagged]
    row.update(candidate=str(folder/'candidate.tar'),flagged=sorted(flagged),candidate_windows=safe,
               status='review' if safe else 'excluded')
    print(folder,n,len(flagged),len(safe),row['status'])
(root/'review-queue.json').write_text(json.dumps(items,indent=2))
