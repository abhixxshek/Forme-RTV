"""Replay a fixed motion clip through all selected native renderers."""
import os,sys,json
from pathlib import Path
from PIL import Image
from native_mirror import initialize,rtv,glfw,np,cv2,perf_counter,ThreadPoolExecutor,MODELS

def instrument():
    # Per-stage wall times include waits and overlap between workers.
    from native_pipeline import Pipeline,PoseTracker,HumanParser
    from upload_live import Uploaded
    from native_blouse import Blouse
    series={}
    def wrap(cls,name):
        original=getattr(cls,name)
        samples=series[cls.__name__+'.'+name]=[]
        def timed(*args,**kwargs):
            start=perf_counter()
            result=original(*args,**kwargs)
            samples.append((perf_counter()-start)*1000)
            return result
        setattr(cls,name,timed)
    for cls,name in ((Pipeline,'finish'),(PoseTracker,'prepare'),(PoseTracker,'track'),
                     (Blouse,'render'),(Uploaded,'fit'),(HumanParser,'__call__')):
        wrap(cls,name)
    return series

def run(codes):
    os.environ['RTV_FPN_TRT']='16'
    frames=[]
    stress=os.environ.get('FORME_MOTION_CHECK')=='1'
    if stress:
        source=cv2.VideoCapture('../training-data/example_video.mp4')
        try:
            for start in (962,1842):
                source.set(cv2.CAP_PROP_POS_FRAMES,start)
                for i in range(25):
                    ok,frame=source.read()
                    if not ok:raise RuntimeError('Missing motion test sequence')
                    frames.append(cv2.copyMakeBorder(cv2.resize(frame,(288,512)),0,0,48,48,cv2.BORDER_REPLICATE))
        finally:
            source.release()
    else:
        source=Image.open('assets/output.gif')
        for i in range(50):
            source.seek(i)
            raw=np.asarray(source.convert('RGB'))
            frames.append(cv2.resize(raw[:,raw.shape[1]//2:,::-1],(384,512)))
    display,pipeline=initialize(384,512,True,True)
    series=instrument()
    report={}
    for code in codes:
        assert code in MODELS,code
        def packets():
            for i in range(150):
                yield i,perf_counter(),code,frames[i%50]
        from queue import Queue,Empty
        q=Queue()
        times=[]
        ages=[]
        valid=[]
        samples=[]
        with ThreadPoolExecutor(max_workers=1) as worker:
            task=worker.submit(pipeline.run,packets(),q.put,False,30)
            for j in range(150):
                while True:
                    try:
                        i,stamp,selected,img,layer,done=q.get(timeout=.2)
                        break
                    except Empty:
                        if task.done():
                            task.result()
                            raise RuntimeError('incomplete')
                assert i==j and selected==code
                glfw.poll_events()
                display.draw(img,layer,(code,'Replay',None,False,0),None)
                if i>=49:
                    if i==49:
                        for values in series.values():values.clear()
                    times.append(perf_counter())
                    if i>=50:
                        ages.append((done-stamp)*1000)
                        valid.append(layer is not None and bool(cv2.countNonZero(layer[:,:,3])))
                        if valid[-1] and i in (50,65,80,95):
                            a=layer[:,:,3:4].astype(np.float32)/255
                            samples.append(cv2.resize((img*(1-a)+layer[:,:,:3]*a).astype(np.uint8),(192,256)))
        task.result()
        report[code]=dict(rendered=sum(valid),fps=sum(valid)/(times[-1]-times[0]),
                          p50_ms=float(np.median(ages)),p95_ms=float(np.percentile(ages,95)))
        if code.startswith('live_'):
            engine=pipeline.blouse.engine
            report[code].update(tensorrt=engine.adaptive is not None,anchored=getattr(engine,'locked',False))
        print(code,report[code],flush=True)
        for stage,values in series.items():
            if values:
                print(stage,len(values),'calls, mean/p95 ms',round(float(np.mean(values)),2),
                      round(float(np.percentile(values,95)),2),flush=True)
        prefix='../tmp/'+code+('-stress' if stress else '')
        if samples:cv2.imwrite(prefix+'-motion.jpg',np.hstack(samples))
        Path(prefix+'-replay.json').write_text(json.dumps(report[code]))
if __name__=='__main__':
    try:run(sys.argv[1:])
    finally:
        if rtv.processor:
            if rtv.processor.pose_pool:rtv.processor.pose_pool.shutdown()
            if getattr(rtv.processor,'full_body',None) is not None:
                rtv.processor.full_body.flat_render=None
            rtv.processor.upper_body.flat_render=None
            import gc
            gc.collect()
        glfw.terminate()

