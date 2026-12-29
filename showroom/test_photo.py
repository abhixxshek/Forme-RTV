"""Offline catalogue and QR-session tests with an isolated DB. --gpu exercises both modes."""
import os, re, sys, tempfile, time, threading, io, subprocess
from pathlib import Path
from unittest.mock import patch

root=Path(__file__).resolve().parents[1]
scratch=tempfile.TemporaryDirectory(dir=root/'tmp',ignore_cleanup_errors=True)
folder=Path(scratch.name)
os.environ['SHOWROOM_DATA']=str(folder)
import app, studio
from werkzeug.serving import make_server
from PIL import Image
example=root/'.rtv/fashn/examples/data'
client=app.app.test_client()
remote={'REMOTE_ADDR':'192.168.1.33'}
url='/api/'+app.PAIR
def collection():
    return client.get(url+'/collection').get_json()
def select(key):
    r=client.post(url+'/select/'+key,base_url='https://localhost',environ_overrides=remote)
    assert r.status_code==204,r.status_code
def tests():
    assert client.get('/owner',environ_overrides=remote).status_code==403
    assert client.get('/owner').status_code==200
    assert client.post('/owner',data={'name':'Test','category':'bad','token':app.OWNER}).status_code==200
    flat='--flat' in sys.argv
    style='flat-lay' if flat else 'model'
    garment=app.SAMPLES/'jin_18_white_bg.jpg' if flat else example/'garment.webp'
    with garment.open('rb') as f:
        res=client.post('/owner',data={'name':'Sample top','category':'tops','source':style,
                         'photo':(f,garment.name),'token':app.OWNER})
    assert res.status_code==303
    item=collection()['items'][0]
    assert item['category']=='tops' and item['source']==style
    key=item['id']
    assert client.get('/qr.svg').status_code==200
    assert client.post(url+'/select/'+key,environ_overrides=remote).status_code==410
    assert client.get('/mobile/'+app.PAIR,base_url='https://localhost',environ_overrides=remote).status_code==200
    select(key)
    nonce=collection()['capture']
    assert nonce and collection()['selected']==key
    select(key)
    assert collection()['capture']!=nonce
    select('rose_rnn')
    assert collection()['selected']=='rose_rnn'
    with patch.object(studio,'jobs',folder),patch.object(studio,'start'):
        c=studio.app.test_client()
        base='http://127.0.0.1:8796'
        assert c.get('/',base_url=base).status_code==200
        with (example/'garment.webp').open('rb') as f:
            res=c.post('/upload',base_url=base,headers={'X-Studio':studio.token},
                   data={'video':(io.BytesIO(b'test'),'take.mp4'),'name':'Studio test',
                         'sleeve':'short','front':(f,'test.webp')})
        assert res.status_code==200
        ref=c.get('/reference/'+res.json['id']+'/front',base_url=base)
        assert ref.status_code==200 and Image.open(io.BytesIO(ref.data)).size==(576,864)
        ref.close()
    print('PASS upload, QR pairing, unpaired denial, retake, RTV selection, Studio references')
    return key

def gpu(key):
    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    server=make_server('127.0.0.1',0,app.app,threaded=True)
    os.environ['SHOWROOM_PORT']=str(server.server_port)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    python=root/'.rtv/Scripts/python.exe'
    script=root/'RTV-main/native_mirror.py'
    video=folder/'fixture.avi'
    code="""import cv2,sys
im=cv2.imread(sys.argv[1])
h,w=im.shape[:2]
v=cv2.VideoWriter(sys.argv[2],cv2.VideoWriter_fourcc(*'MJPG'),30,(w,h))
assert v.isOpened()
for i in range(60): v.write(im)
v.release()"""
    env=dict(os.environ,PYTHONPATH=str(root/'.rtv/packages'))
    subprocess.run([python,'-c',code,example/'model.webp',video],env=env,check=True)
    test="""import sys,runpy,os
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).parent))
sys.argv=sys.argv[1:]
import mirror_worker
from native_display import Display
original=Display.draw
def draw(self,frame,garment,state,*args):
    if state[1].startswith('Ready') and not os.path.exists('../tmp/fashn-result.png'):
        mirror_worker.cv2.imwrite('../tmp/fashn-result.png',frame)
    return original(self,frame,garment,state,*args)
Display.draw=draw
runpy.run_path(sys.argv[0],run_name='__main__')"""
    out=root/'tmp'/('fashn-'+folder.name+'.png')
    test=test.replace('../tmp/fashn-result.png','../tmp/'+out.name)
    proc=subprocess.Popen([python,'-u','-c',test,script,'--hidden','--fast','--video',video,'--seconds','210'],
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    stage=0
    try:
        for line in proc.stdout:
            if not line.strip():continue
            print(line.rstrip(),flush=True)
            if 'HD photo failed' in line: break
            if line.startswith('Native rose_rnn') and float(line.split()[2])>0:
                if stage==0:
                    select(key)
                    stage=1
                elif stage==2:
                    stage=3
                    break
            if stage==1 and out.exists():
                select('rose_rnn')
                stage=2
        assert stage==3,stage
        print('PASS live -> HD photo -> live',out)
    finally:
        proc.terminate()
        proc.wait()
        server.shutdown()

if __name__=='__main__':
    key=tests()
    if '--gpu' in sys.argv: gpu(key)
    client.post(url+'/end')
    assert client.get(url+'/collection').status_code==410
    assert client.get('/api/'+app.PAIR+'/collection').json['capture'] is None
    print('PASS session reset')
