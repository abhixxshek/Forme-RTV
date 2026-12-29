"""Benchmark full native rendering with measured stage times (stages overlap)."""
from collections import defaultdict
from time import perf_counter
import native_mirror as m
import native_pipeline as p
import numpy as np

stats=defaultdict(list)
def wrap(owner,name):
    fn=getattr(owner,name)
    def timed(*a,**kw):
        t=perf_counter()
        result=fn(*a,**kw)
        stats[name].append(1000*(perf_counter()-t))
        return result
    setattr(owner,name,timed)

for cls,key in [(p.HumanParser,'__call__'),(p.PoseTracker,'track'),(p.PoseTracker,'prepare'),
                (p.Pipeline,'finish'),(p.Pipeline,'synthesize'),(p,'replace_clothing'),
                (m.rtv.FrameProcessor,'body_frame'),(m.rtv.FrameProcessor,'dense_frame')]:
    wrap(cls,key)
if __name__=='__main__':
    try:m.main()
    finally:
        for key,data in stats.items():
            x=data[-80:]
            print(key,len(data),'mean',round(np.mean(x),2),'median',round(np.median(x),2),'p95',round(np.percentile(x,95),2))
