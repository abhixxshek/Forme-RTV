from pathlib import Path
import json, os, re, secrets, sqlite3, subprocess, threading, uuid
from flask import Flask, request, abort, jsonify, render_template, send_file
from PIL import Image, ImageOps
from io import BytesIO
import msvcrt

base=Path(__file__).resolve().parent
root=base.parent
jobs=root/'training-data'/'studio'
jobs.mkdir(parents=True,exist_ok=True)
rtv=root/'RTV-main'
python=root/'.rtv/Scripts/python.exe'
data=Path(os.getenv('SHOWROOM_DATA',base/'data'))
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=4*1024**3
token=secrets.token_hex(24)
lock=threading.RLock()
active=None
busy={'Segmenting','Packing','Preparing','Training','Optimizing'}
initial_models={'blouse':rtv/'checkpoints/author_recurrent_v1/recurrent-five-pass.pth',
                **{name:root/'training-data/pretrained'/f'{name}_seq_vmssdp2ta_576/latest_net_G.pth'
                   for name in ('coat','dress','han')}}

def read(path):
    return json.loads(path.read_text())

def save(path,info):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(info))
    tmp.replace(path)

def project(key):
    if not re.fullmatch('g_[0-9a-f]{16}',key) or not (jobs/key/'job.json').exists():
        abort(404)
    return jobs/key

def state(folder):
    info=read(folder/'job.json')
    if info['stage'] in busy and active!=folder.name:
        info.update(stage='Interrupted',error='Worker stopped. Resume the last stage.')
    return info

def update(folder,**changes):
    with lock:
        info=read(folder/'job.json')
        info.update(changes)
        save(folder/'job.json',info)

def tail(path):
    if not path.exists(): return ''
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-3000))
        return stream.read().decode(errors='replace')

def worker(folder,action):
    global active
    out=folder/'model'
    seq=folder/'seq'
    env=os.environ.copy()
    def run(stage,script,*args):
        update(folder,stage=stage)
        with (folder/'run.log').open('a') as log:
            print(stage,file=log,flush=True)
            result=subprocess.run([str(python),'-u',str(rtv/script),*map(str,args)],
                                  cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(tail(folder/'run.log').strip().splitlines()[-1])
    try:
        if action=='segment':
            run('Segmenting','studio_masks.py',folder,'segment')
            update(folder,stage='Review',**read(folder/'video.json'))
            return
        info=read(folder/'job.json')
        count=info['count']
        cut=min(count-8,int(count*.9))//8*8
        env.update(RTV_DATASET=str(seq),RTV_OUTPUT=str(out),RTV_SPLIT=str(cut))
        if action=='train':
            if not (folder/'masks.tar').exists():
                run('Packing','studio_masks.py',folder,'pack')
            manifest=seq/'dataset_info.json'
            meta=read(manifest) if manifest.exists() else {}
            if len(meta.get('retained',[]))+len(meta.get('skipped',[]))!=count:
                run('Preparing','prepare_take.py',folder/'take.mp4',folder/'masks.tar',seq,
                    '--sequence','--resume','--limit',count)
            ids=set(read(seq/'dataset_info.json')['retained'])
            windows=sum(ids.issuperset(range(i,i+8)) for i in range(0,cut,8))
            if not windows or not any(ids.issuperset(range(i,i+8)) for i in range(cut,count-7)):
                raise ValueError('Insufficient tracked frames. Record a longer full-body take with visible arms and hips.')
            total=windows*info['epochs']
            update(folder,total=total)
            initial=initial_models.get(info.get('initial'))
            run('Training','train_full.py','--epochs',info['epochs'],'--steps',total,
                *(['--initial-generator',initial] if initial else []))
            if not (out/'latest_net_G.pth').is_file(): raise ValueError('Missing generator weights')
            update(folder,stage='Trained')
            return
        run('Optimizing','benchmark_trt_recurrent.py','--checkpoint',out/'latest_net_G.pth',
            '--start',cut,'--count',count-cut if count-cut<96 else 96,'--skip-video','--level',5)
        metrics=read(out/'latest_net_G.result.json')
        if not (out/metrics['plan']).is_file(): raise ValueError('Missing TensorRT engine')
        update(folder,stage='Ready',**metrics)
    except Exception as exc:
        update(folder,stage='Failed',error=str(exc))
    finally:
        with lock: active=None

def start(folder,action,**options):
    global active
    if active: abort(409,'Another job is running.')
    update(folder,stage={'segment':'Segmenting','train':'Packing','optimize':'Optimizing'}[action],
           action=action,error='',**options)
    active=folder.name
    threading.Thread(target=worker,args=(folder,action),daemon=True).start()

@app.before_request
def authorize():
    if request.host!='127.0.0.1:8796' or request.remote_addr!='127.0.0.1': abort(403)
    if request.method=='POST' and request.headers.get('X-Studio')!=token: abort(403)

@app.errorhandler(400)
@app.errorhandler(409)
@app.errorhandler(413)
def invalid(error):
    return jsonify(error=error.description),error.code

@app.get('/')
def page():
    return render_template('studio.html',token=token)

@app.get('/jobs')
def listing():
    with lock:
        items=[]
        for path in sorted(jobs.glob('g_*/job.json'),key=lambda p:p.stat().st_mtime,reverse=True):
            folder=path.parent
            info=state(folder)
            log=tail(folder/'run.log')
            info['log']=log[-1000:]
            progress=tail(folder/'model/progress.jsonl').splitlines()
            if progress:
                try:
                    last=json.loads(progress[-1])
                    info['step']=last['step']
                    info['minutes']=round((info['total']-last['step'])*last['seconds']/60)
                except ValueError: pass
            previews=list((folder/'model').glob('step-*.jpg'))
            if previews: info['preview']=max(int(p.stem[5:]) for p in previews)
            if (folder/'model/latest_net_G.validation.jpg').is_file() and info['stage'] in ('Ready','Published'):
                info['preview']='validation'
            items.append(info)
        return jsonify(items=items,active=active)

REFERENCES=('front','back','left','right','collar','fabric','print')

def collect_references():
    images={}
    for view in REFERENCES:
        upload=request.files.get(view)
        if not upload: continue
        try:
            with Image.open(upload.stream) as im:
                if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>25000000:
                    raise ValueError()
                image=ImageOps.exif_transpose(im).convert('RGB')
                image.thumbnail((3000,3000),Image.Resampling.LANCZOS)
                stream=BytesIO()
                image.save(stream,'JPEG',quality=97,subsampling=0)
                images[view]=stream.getvalue()
        except (ValueError,OSError,Image.DecompressionBombError):
            abort(400,f'Choose a valid {view} reference under 25 megapixels.')
    return images

@app.get('/reference/<key>/<view>')
def reference(key,view):
    if view not in REFERENCES: abort(404)
    path=project(key)/'references'/(view+'.jpg')
    if not path.exists(): abort(404)
    return send_file(path)

@app.post('/upload')
def upload():
    name=request.form.get('name','').strip()
    video=request.files.get('video')
    sleeve=request.form.get('sleeve')
    mask_class=request.form.get('mask_class','top')
    if mask_class not in ('top','dress'):abort(400,'Choose a garment type.')
    if not video or not 1<=len(name)<=80 or sleeve not in ('short','long'):
        abort(400,'Choose a video, sleeve type and garment name.')
    # Parse the multipart stream outside the lock so progress polling stays responsive.
    references=collect_references()
    with lock:
        if active: abort(409,'Another job is running.')
        key='g_'+uuid.uuid4().hex[:16]
        folder=jobs/key
        folder.mkdir()
        video.save(folder/'take.mp4')
        if references:
            (folder/'references').mkdir()
            for view,pixels in references.items():
                (folder/'references'/(view+'.jpg')).write_bytes(pixels)
        save(folder/'job.json',dict(id=key,name=name,sleeve=sleeve,mask_class=mask_class,references=list(references)))
        start(folder,'segment')
    return jsonify(id=key)

@app.route('/frame/<key>/<int:index>/<kind>',methods=['GET','POST'])
def frame(key,index,kind):
    folder=project(key)
    with lock:
        info=state(folder)
        if index>=info.get('count',0) or kind not in ('photo','mask'): abort(404)
        path=folder/'frames'/('%06d'%index)
        file=path.with_suffix('.png' if kind=='mask' else '.jpg')
        if request.method=='GET':
            return send_file(BytesIO(file.read_bytes()),mimetype='image/png' if kind=='mask' else 'image/jpeg',max_age=0)
        if kind!='mask' or info['stage']!='Review': abort(409,'Training masks are locked.')
        if request.content_length is None or request.content_length>8000000: abort(413)
        with Image.open(BytesIO(request.data)) as im, Image.open(path.with_suffix('.jpg')) as ref:
            if im.size!=ref.size or im.format!='PNG': abort(400,'Mask dimensions do not match.')
            im.convert('L').point(lambda v:255 if v>=128 else 0).save(file.with_suffix('.tmp'),'PNG')
        file.with_suffix('.tmp').replace(file)
        return jsonify(saved=True)

@app.get('/preview/<key>/<int:step>')
def preview(key,step):
    return send_file(project(key)/'model'/f'step-{step}.jpg')

@app.get('/preview/<key>/validation')
def validation(key):
    return send_file(project(key)/'model/latest_net_G.validation.jpg')

def publish(folder,info):
    key=folder.name
    plan=folder/'model'/info['plan']
    if not plan.is_file(): abort(409,'Engine is missing.')
    frame=folder/'frames'/('%06d'%info['cover'])
    with Image.open(frame.with_suffix('.jpg')) as photo, Image.open(frame.with_suffix('.png')) as mask:
        box=mask.getbbox()
        if not box: abort(409,'Empty cover mask')
        canvas=Image.new('RGB',photo.size,'white')
        canvas.paste(photo,mask=mask)
        canvas.crop(box).save(data/(key+'.jpg'),quality=95)
    save(folder/'published.json',dict(plan=plan.name,sleeve=info['sleeve']))
    with sqlite3.connect(data/'collection.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS garments (id TEXT PRIMARY KEY, name TEXT, photo TEXT)')
        db.execute('INSERT OR IGNORE INTO garments VALUES (?,?,?)',(key,info['name'],'/photos/'+key+'.jpg'))
    update(folder,stage='Published')

@app.post('/job/<key>/<action>')
def command(key,action):
    folder=project(key)
    with lock:
        info=state(folder)
        stage=info['stage']
        if action=='train' and stage=='Review':
            epochs=request.form.get('epochs',0,type=int)
            cover=request.form.get('cover',-1,type=int)
            if not 1<=epochs<=100 or not 0<=cover<info['count']: abort(400,'Invalid training settings')
            with Image.open(folder/'frames'/f'{cover:06d}.png') as mask:
                if not mask.getbbox(): abort(400,'Select a frame with a garment as the cover.')
            initial=request.form.get('initial','scratch')
            if initial!='scratch' and (initial not in initial_models or not initial_models[initial].is_file()):
                abort(400,'The selected starting model is unavailable.')
            start(folder,action,epochs=epochs,cover=cover,initial=initial)
        elif action=='optimize' and stage=='Trained': start(folder,action)
        elif action=='retry' and stage in ('Failed','Interrupted'): start(folder,info['action'])
        elif action=='publish' and stage=='Ready': publish(folder,info)
        else: abort(409,'Refresh the project and check its stage.')
    return jsonify(ok=True)

if __name__=='__main__':
    with (jobs/'server.lock').open('a+b') as guard:
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        except PermissionError:
            raise SystemExit('Studio is locked by another process. Open http://127.0.0.1:8796/ to use the existing session.')
        app.run(host='127.0.0.1',port=8796,threaded=True)

